"""LoRA / QLoRA training for long-context classification with a frozen answer span.

Loss is computed only on the answer tokens, so the prompt length (and the amount
of history kept) is decoupled from the learning signal. Sequences are padded to
a fixed budget or to the per-row length, both with an attention mask.
"""
import argparse
import json
import math
import random
import statistics
import time
from collections import Counter
from pathlib import Path

import torch

from . import common as C

RESERVE = 64          # tokens held back so prompt+answer fits the budget
EPOCHS = 2
ACCUM = 8
LR = 1e-4
LORA_R = 16
PAD_MODE = "fixed"
MAX_STEPS = 0
EVAL_SPLIT = "dev"
EVAL_ROWS = 100


def stratified_subset(keys, gold, n, seed):
    """Proportional class sample; the largest-remainder rule breaks ties by name."""
    if not n or n >= len(keys):
        return list(keys)
    by = {}
    for k in keys:
        by.setdefault(gold[k], []).append(k)
    total = len(keys)
    exact = {lab: len(rows) * n / total for lab, rows in by.items()}
    quota = {lab: int(v) for lab, v in exact.items()}
    order = sorted(by, key=lambda lab: (-(exact[lab] - quota[lab]), lab))
    for lab in order[: n - sum(quota.values())]:
        quota[lab] += 1
    rng = random.Random(seed)
    out = []
    for lab in sorted(by):
        pool = sorted(by[lab])
        rng.shuffle(pool)
        out += pool[: quota[lab]]
    rng.shuffle(out)
    return out


def encode(tok, row, answer, budget):
    old = C.MAX_LEN
    C.MAX_LEN = budget
    try:
        text, _, kept = C.build_prompt(tok, row)
    finally:
        C.MAX_LEN = old
    pid = tok(text, add_special_tokens=False)["input_ids"]
    aid = tok(answer, add_special_tokens=False)["input_ids"]
    return pid, aid, kept


def pack(tok, pid, aid, total, pad_mode):
    target = total if pad_mode == "fixed" else min(total, len(pid) + len(aid))
    pad = target - len(pid) - len(aid)
    assert pad >= 0, (len(pid), len(aid), total)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids = pid + aid + [pad_id] * pad
    am = [1] * (len(pid) + len(aid)) + [0] * pad
    return ids, am


def completion_loss_padded(model, ids, am, prompt_len, ans_len):
    import torch.nn.functional as F
    body, head = C.backbone_parts(model)
    with C.bf16_autocast():
        hidden = body(input_ids=ids, attention_mask=am, use_cache=False).last_hidden_state
        hidden = hidden[:, prompt_len - 1: prompt_len - 1 + ans_len]
        logits = head(hidden).float()
    target = ids[:, prompt_len: prompt_len + ans_len]
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), target.reshape(-1))


def evaluate(model, tok, features, gold, keys, tag, out_dir):
    """Greedy decode on a split; used to watch for prediction collapse."""
    old_budget = C.MAX_LEN
    model.eval()
    C.disable_gradient_checkpointing(model)
    preds, raws = {}, {}
    t0 = time.time()
    with torch.no_grad():
        for i, k in enumerate(keys):
            text, _, _ = C.build_prompt(tok, features[k])
            batch = tok(text, return_tensors="pt").to(C.torch_device())
            gen = model.generate(**batch, max_new_tokens=48, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
            raw = tok.decode(gen[0][batch["input_ids"].shape[1]:],
                             skip_special_tokens=True).strip()
            raws[k] = raw
            preds[k] = C.parse_label(raw)
            if (i + 1) % 20 == 0:
                print("  eval %d/%d %.0fs" % (i + 1, len(keys), time.time() - t0), flush=True)
    model.train()
    C.enable_gradient_checkpointing(model)
    C.MAX_LEN = old_budget
    scored = {k: v for k, v in preds.items() if v}
    m = C.metrics(scored, {k: gold[k] for k in keys})
    m["parse_fail"] = sum(1 for k in keys if not preds[k])
    m["collapsed"] = m["primary_class_share"] > 0.6
    m["seconds"] = round(time.time() - t0, 1)
    m["tag"] = tag
    (out_dir / ("metrics_%s.json" % tag)).write_text(
        json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    C.write_jsonl(out_dir / ("preds_%s.jsonl" % tag),
                  [{"_key": k, "pred": preds[k], "gold": gold[k], "raw": raws[k]} for k in keys])
    print(json.dumps({k: m[k] for k in ("n", "acc", "macro_f1", "primary_class_share",
                                       "parse_fail", "seconds")}), flush=True)
    return m


def main():
    ap = argparse.ArgumentParser(
        description="Long-context LoRA / QLoRA training with an answer-span loss.")
    C.add_common_args(ap, default_max_len=3072)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--accum", type=int, default=ACCUM)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--lora_r", "--lora-r", dest="lora_r", type=int, default=LORA_R)
    ap.add_argument("--train_rows", "--train-rows", dest="train_rows", type=int, default=0,
                    help="Proportional subsample of the train split; 0 means all rows.")
    ap.add_argument("--eval_rows", "--eval-rows", dest="eval_rows", type=int, default=EVAL_ROWS,
                    help="0 means every selected eval row.")
    ap.add_argument("--eval_split", "--eval-split", dest="eval_split",
                    choices=["dev", "test", "none"], default=None)
    ap.add_argument("--pad_mode", "--pad-mode", dest="pad_mode",
                    choices=["fixed", "dynamic"], default=PAD_MODE,
                    help="fixed pads every row to --max_len, dynamic pads to the row length.")
    ap.add_argument("--max_steps", "--max-steps", "--smoke_steps", "--smoke-steps",
                    dest="max_steps", type=int, default=MAX_STEPS,
                    help="Optimizer step cap; 0 means a full run.")
    ap.add_argument("--reserve", type=int, default=RESERVE,
                    help="Tokens kept free for the answer when truncating history.")
    ap.add_argument("--save_on_cpu", "--save-on-cpu", dest="save_on_cpu", action="store_true",
                    default=False,
                    help="Keep the loss graph in CPU pinned memory during backward; "
                         "trades step time for activation memory.")
    args = ap.parse_args()

    C.apply_task(args)
    C.configure(args)
    C.require_model_dir()
    max_len = args.max_len
    C.MAX_LEN = max_len
    epochs = args.epochs
    accum = args.accum
    lr = args.lr
    lora_r = args.lora_r
    pad_mode = args.pad_mode
    max_steps = args.max_steps
    save_on_cpu = args.save_on_cpu
    seed = C.SEED
    out_dir = Path(args.output_dir) if args.output_dir else Path("runs") / (args.tag or "run")
    out_dir = out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    random.seed(seed)

    ds = C.load_dataset()
    report = C.verify_split(ds)
    for note in report["warnings"]:
        print("WARN " + note, flush=True)
    if report["errors"]:
        raise SystemExit("split contract violated:\n  " + "\n  ".join(report["errors"]))
    print("split contract ok: " + json.dumps({k: len(v) for k, v in ds["split"].items()}),
          flush=True)

    gold_all = C.gold_of(ds, list(ds["features"]))
    train_keys = list(ds["split"]["train"])
    dev_keys = list(ds["split"]["dev"])
    test_keys = list(ds["split"]["test"])
    eval_split = args.eval_split or ("dev" if dev_keys else "test")
    if eval_split == "none":
        eval_keys = []
    elif eval_split == "dev":
        eval_keys = list(dev_keys)
    else:
        eval_keys = list(test_keys)
    if args.train_rows:
        train_keys = stratified_subset(train_keys, gold_all, args.train_rows, seed)
    if args.eval_rows and args.eval_rows > 0:
        eval_keys = eval_keys[: args.eval_rows]

    assert not (set(train_keys) & set(test_keys)), "train/test overlap"
    assert not (set(train_keys) & set(eval_keys)), "train/eval overlap"
    dist = Counter(gold_all[k] for k in train_keys)
    print("train %d %s | eval %s %d | precision %s | pad %s | max_len %d" % (
        len(train_keys), {C.short(k): v for k, v in dist.items()}, eval_split,
        len(eval_keys), C.PRECISION, pad_mode, max_len), flush=True)

    quant = C.PRECISION == "4bit"
    tok, model = C.load_model(quant=quant)
    model = C.attach_lora(model, quant=quant, r=lora_r)
    model.train()
    gc_status = C.gradient_checkpointing_status(model)
    print("gradient_checkpointing " + json.dumps(gc_status), flush=True)

    encoded = []
    for k in train_keys:
        pid, aid, kept = encode(tok, ds["features"][k], C.answer_text(gold_all[k]),
                                max_len - args.reserve)
        ids, am = pack(tok, pid, aid, max_len, pad_mode)
        encoded.append((k, ids, am, len(pid), len(aid), kept))
    toks = [p + a for _, _, _, p, a, _ in encoded]
    print("train tokens mean %d p90 %d max %d | budget %d | hist kept mean %.1f" % (
        round(statistics.mean(toks)), sorted(toks)[int(len(toks) * .9)], max(toks), max_len,
        statistics.mean(e[5] for e in encoded)), flush=True)
    C.write_jsonl(out_dir / "train_manifest.jsonl",
                  [{"_key": k, "label": gold_all[k], "prompt_tokens": p, "answer_tokens": a,
                    "hist_kept": kept} for k, _, _, p, a, kept in encoded])

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    steps_per_epoch = math.ceil(len(encoded) / accum)
    planned_steps = steps_per_epoch * epochs
    total_steps = max_steps if max_steps > 0 else planned_steps
    warmup = max(1, int(total_steps * 0.05))

    def lr_at(step):
        if step < warmup:
            return lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    gstep = 0
    history = []
    train_start = time.time()
    stop = False
    for ep in range(1, epochs + 1):
        t0 = time.time()
        running, micro = 0.0, 0
        for i, (k, ids_l, am_l, plen, alen, _) in enumerate(encoded):
            ids = torch.tensor([ids_l], device=C.torch_device())
            am = torch.tensor([am_l], device=C.torch_device())
            if save_on_cpu:
                with torch.autograd.graph.save_on_cpu(pin_memory=True):
                    loss = completion_loss_padded(model, ids, am, plen, alen) / accum
                    loss.backward()
            else:
                loss = completion_loss_padded(model, ids, am, plen, alen) / accum
                loss.backward()
            running += float(loss.detach()) * accum
            micro += 1
            if micro % accum == 0 or i + 1 == len(encoded):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                for group in opt.param_groups:
                    group["lr"] = lr_at(gstep)
                opt.step()
                opt.zero_grad(set_to_none=True)
                gstep += 1
                if gstep % 5 == 0 and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if gstep <= 2 or gstep % 10 == 0 or gstep >= total_steps:
                    mem = ""
                    if torch.cuda.is_available():
                        mem = " mem %.2f/%.2fGB" % (
                            torch.cuda.memory_allocated() / 2 ** 30,
                            torch.cuda.memory_reserved() / 2 ** 30)
                    print("ep%d step %d/%d loss %.4f lr %.2e%s %.0fs" % (
                        ep, gstep, total_steps, running / (micro or 1),
                        opt.param_groups[0]["lr"], mem, time.time() - t0), flush=True)
                running, micro = 0.0, 0
                if max_steps and gstep >= max_steps:
                    stop = True
                    break
        model.save_pretrained(str(out_dir / ("adapter_e%d" % ep)))
        print("epoch %d done in %.0fs, adapter saved" % (ep, time.time() - t0), flush=True)
        if eval_keys:
            history.append(evaluate(model, tok, ds["features"], gold_all, eval_keys,
                                    "e%d" % ep, out_dir))
            model.train()
        if stop:
            break

    (out_dir / "train_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    elapsed = time.time() - train_start
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
    run_config = {
        "task_config": C.TASK["path"],
        "model_dir": str(C.MODEL_DIR),
        "precision": C.PRECISION,
        "attn_impl": C.ATTN_IMPL,
        "data_dir": str(C.DATA_DIR) if C.DATA_DIR else None,
        "output_dir": str(out_dir),
        "tag": C.TAG,
        "max_len": max_len,
        "max_history": C.HIST_K,
        "seed": seed,
        "epochs": epochs,
        "accum": accum,
        "lr": lr,
        "lora_r": lora_r,
        "pad_mode": pad_mode,
        "save_on_cpu": save_on_cpu,
        "eval_split": eval_split,
        "gradient_checkpointing": gc_status,
        "train_keys": len(train_keys),
        "eval_keys": len(eval_keys),
        "steps": gstep,
        "planned_steps": planned_steps,
        "peak_vram_gb": round(peak, 2),
        "step_time_sec": round(elapsed / max(1, gstep), 2),
        "elapsed_sec": round(elapsed, 1),
    }
    (out_dir / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(run_config, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
