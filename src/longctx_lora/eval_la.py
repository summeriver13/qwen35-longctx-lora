"""Logit-adjusted evaluation: fit the class prior on dev, freeze it, score test.

Protocol:
  1. score the dev split for every saved adapter epoch,
  2. fit a single temperature tau on dev (macro-F1 objective, ties break low),
  3. freeze tau and the train prior, then score the test split once,
  4. report adjusted and unadjusted results plus paired tests against any
     baseline prediction file and any second score file.
"""
import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import torch

from . import common as C

TAU_GRID = [round(0.05 * i, 2) for i in range(0, 41)]
TRAIN_BUDGET = 3008


def fit_tau(rows, gold, prior, name):
    curve = []
    for tau in TAU_GRID:
        bias = {lab: tau * math.log(prior[lab]) for lab in C.TASK["labels"]}
        m, _ = C.evaluate_scores(rows, gold, bias)
        curve.append({"tau": tau, "acc": m["acc"], "macro_f1": m["macro_f1"],
                      "primary_class_share": m["primary_class_share"]})
    best = max(curve, key=lambda c: (c["macro_f1"], -c["tau"]))
    print("%s dev best tau=%.2f acc=%.4f macro=%.4f primary=%.4f" % (
        name, best["tau"], best["acc"], best["macro_f1"], best["primary_class_share"]),
        flush=True)
    return best, curve


def bootstrap(pred_a, pred_b, gold, n=1000, seed=0):
    keys = sorted(k for k in pred_a if k in pred_b and k in gold)
    if n <= 0 or not keys:
        return {"n": 0, "f1_diff_mean": 0.0, "f1_ci": [0.0, 0.0],
                "acc_diff_mean": 0.0, "acc_ci": [0.0, 0.0]}
    rng = random.Random(seed)
    df1, dacc = [], []
    for _ in range(n):
        sample = [keys[rng.randrange(len(keys))] for _ in keys]
        pa = {i: pred_a[k] for i, k in enumerate(sample)}
        pb = {i: pred_b[k] for i, k in enumerate(sample)}
        g = {i: gold[k] for i, k in enumerate(sample)}
        ma, mb = C.metrics(pa, g), C.metrics(pb, g)
        df1.append(ma["macro_f1"] - mb["macro_f1"])
        dacc.append(ma["acc"] - mb["acc"])
    df1.sort()
    dacc.sort()
    q = lambda v, p: round(v[int(p * (len(v) - 1))], 4)
    return {"n": n, "f1_diff_mean": round(sum(df1) / n, 4),
            "f1_ci": [q(df1, 0.025), q(df1, 0.975)],
            "acc_diff_mean": round(sum(dacc) / n, 4),
            "acc_ci": [q(dacc, 0.025), q(dacc, 0.975)]}


def mcnemar(a, b, gold):
    keys = [k for k in a if k in b and k in gold]
    b2w = sum(1 for k in keys if a[k] == gold[k] and b[k] != gold[k])
    w2c = sum(1 for k in keys if a[k] != gold[k] and b[k] == gold[k])
    n = b2w + w2c
    if n:
        k = min(b2w, w2c)
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    else:
        p = 1.0
    return {"n": len(keys), "a_right_b_wrong": b2w, "a_wrong_b_right": w2c, "p": round(p, 4)}


def read_run_config(run_dir):
    if run_dir is None or not run_dir.exists():
        return {}
    exact = run_dir / "run_config.json"
    if exact.exists():
        return json.loads(exact.read_text(encoding="utf-8"))
    candidates = sorted(run_dir.glob("run_config*.json"))
    if candidates:
        return json.loads(candidates[-1].read_text(encoding="utf-8"))
    return {}


def score_labels(model, tok, text, pad_id, batch_size):
    """Sum log-probability of each candidate answer string, given one prompt."""
    pid = tok(text, add_special_tokens=False)["input_ids"]
    seqs = []
    for label in C.TASK["labels"]:
        aid = tok(C.answer_text(label), add_special_tokens=False)["input_ids"]
        seqs.append((pid + aid, len(pid), len(aid)))
    body, head = C.backbone_parts(model)
    scores = []
    batch_size = max(1, int(batch_size))
    for start in range(0, len(seqs), batch_size):
        chunk = seqs[start:start + batch_size]
        maxlen = max(len(s[0]) for s in chunk)
        ids = torch.tensor([s[0] + [pad_id] * (maxlen - len(s[0])) for s in chunk],
                           device=C.torch_device())
        am = torch.tensor([[1] * len(s[0]) + [0] * (maxlen - len(s[0])) for s in chunk],
                          device=C.torch_device())
        hidden = body(input_ids=ids, attention_mask=am, use_cache=False).last_hidden_state
        for j, (_, plen, alen) in enumerate(chunk):
            h = hidden[j:j + 1, plen - 1: plen - 1 + alen]
            logp = torch.log_softmax(head(h).float(), -1)
            tgt = ids[j:j + 1, plen:plen + alen].unsqueeze(-1)
            scores.append(round(float(logp.gather(-1, tgt).sum()), 4))
    return scores


def collect(model, tok, features, keys, tag, out_dir, score_batch_size=4):
    path = out_dir / ("la_scores_%s.jsonl" % tag)
    done = {}
    if path.exists():
        done = {r["_key"]: r for r in C.read_jsonl(path)}
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    t0 = time.time()
    with torch.no_grad():
        for i, k in enumerate(keys):
            if k in done:
                continue
            text, n, kept = C.build_prompt(tok, features[k])
            sc = score_labels(model, tok, text, pad_id, score_batch_size)
            done[k] = {"_key": k, "prompt_tokens": n, "hist_kept": kept,
                       "scores": dict(zip(C.TASK["labels"], sc))}
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(done[k], ensure_ascii=False) + "\n")
            if (i + 1) % 20 == 0:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print("  %s %d/%d %.0fs" % (tag, i + 1, len(keys), time.time() - t0), flush=True)
    return [done[k] for k in keys if k in done]


def preds_from_file(path):
    """Accept either explicit predictions or per-class scores."""
    out = {}
    for row in C.read_jsonl(path):
        key = row.get("_key")
        if key is None:
            continue
        if row.get("pred"):
            out[key] = row["pred"]
        elif row.get("scores"):
            out[key] = C.argmax_with(row["scores"], {lab: 0.0 for lab in C.TASK["labels"]})
    return out


def main():
    ap = argparse.ArgumentParser(
        description="Dev-fitted prior adjustment, frozen and applied to the test split.")
    C.add_common_args(ap, default_max_len=TRAIN_BUDGET)
    ap.add_argument("--run_dir", "--run-dir", dest="run_dir", default=None,
                    help="Training output directory; inherits its run_config.json.")
    ap.add_argument("--adapter_dir", "--adapter-dir", dest="adapter_dir", default=None,
                    help="One adapter directory, or a parent holding adapter_e1/e2.")
    ap.add_argument("--score_batch_size", "--score-batch-size", dest="score_batch_size",
                    type=int, default=4, help="Candidate answers scored per forward pass.")
    ap.add_argument("--limit", type=int, default=0, help="Score only the first N rows (smoke).")
    ap.add_argument("--bootstrap_n", "--bootstrap-n", dest="bootstrap_n", type=int, default=1000)
    ap.add_argument("--baseline_scores", "--baseline-scores", dest="baseline_scores",
                    default=None, help="Prediction or score file for the primary comparison.")
    ap.add_argument("--compare_scores", "--compare-scores", dest="compare_scores", default=None,
                    help="Score file of a second system to compare against.")
    ap.add_argument("--zero_shot", "--zero-shot", dest="zero_shot", action="store_true",
                    default=False,
                    help="Score the backbone as loaded: no adapter directory is read.")
    args = ap.parse_args()

    C.apply_task(args)
    run_dir = Path(args.run_dir).expanduser().resolve() if args.run_dir else None
    cfg = read_run_config(run_dir)
    if cfg:
        if not args.model_dir:
            args.model_dir = cfg.get("model_dir")
        if args.max_history == C.DEFAULT_MAX_HISTORY and cfg.get("max_history") is not None:
            args.max_history = cfg["max_history"]
        if args.max_len == TRAIN_BUDGET and cfg.get("max_len"):
            args.max_len = max(128, int(cfg["max_len"]) - 64)
        if not args.bf16_lora and not args.load_in_4bit and cfg.get("precision") == "bf16":
            args.bf16_lora = True
        if not args.tag:
            args.tag = cfg.get("tag")
    if run_dir and not args.output_dir:
        args.output_dir = str(run_dir)
    C.configure(args)
    C.require_model_dir()
    tag = C.TAG or ""
    out_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else (
        run_dir or Path("runs") / (tag or "run"))
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = C.load_dataset()
    split = ds["split"]
    if not args.limit:
        report = C.verify_split(ds)
        for note in report["warnings"]:
            print("WARN " + note, flush=True)
        if report["errors"]:
            raise SystemExit("split contract violated:\n  " + "\n  ".join(report["errors"]))
    dev_keys, test_keys = split["dev"], split["test"]
    dev_sel = dev_keys[: args.limit] if args.limit else dev_keys
    test_sel = test_keys[: args.limit] if args.limit else test_keys
    gold = C.gold_of(ds, list(ds["labels"]))
    train_keys = split["train"]
    prior = {lab: sum(1 for k in train_keys if gold.get(k) == lab) / max(1, len(train_keys))
             for lab in C.TASK["labels"]}
    print("dev %d %s | train %d | test %d | prior %s | limit %d" % (
        len(dev_sel), {C.short(k): v for k, v in Counter(gold[k] for k in dev_sel).items()},
        len(train_keys), len(test_sel), {C.short(k): round(v, 4) for k, v in prior.items()},
        args.limit), flush=True)

    zero_shot = args.zero_shot
    explicit = Path(args.adapter_dir).expanduser().resolve() if args.adapter_dir else None
    specific = explicit if explicit and (explicit / "adapter_config.json").exists() else None
    adapter_root = specific.parent if specific else (explicit or run_dir or out_dir)

    def adapter_dir(epoch):
        for name in ("adapter_%s%s" % (epoch, tag), "adapter_%s" % epoch):
            candidate = adapter_root / name
            if candidate.exists():
                return candidate
        return adapter_root / ("adapter_%s%s" % (epoch, tag))

    single = False
    if zero_shot:
        # One arm only: the backbone weights, scored the same way as an adapter arm.
        arms = ("raw",)
        e1_dir = e2_dir = None
    else:
        arms = ("e1", "e2")
        if specific:
            e1_dir = e2_dir = specific
            single = True
        else:
            e1_dir, e2_dir = adapter_dir("e1"), adapter_dir("e2")
            if e1_dir.exists() and not e2_dir.exists():
                e2_dir = e1_dir
                single = True
        if not e1_dir.exists() or not e2_dir.exists():
            raise SystemExit("missing adapters in %s: %s, %s" % (adapter_root, e1_dir, e2_dir))
        if single:
            print("single adapter for both epochs: %s" % e1_dir, flush=True)

    quant = C.PRECISION == "4bit"
    tok, base = C.load_model(quant=quant)
    if zero_shot:
        print("zero-shot: no adapter loaded, scoring the backbone weights", flush=True)
        model = base
        model.eval()
    else:
        from peft import PeftModel
        model = PeftModel.from_pretrained(base, str(e1_dir), adapter_name="e1")
        model.load_adapter(str(e2_dir), adapter_name="e2")
        model.eval()

    report = {
        "protocol": {"dev_n": len(dev_sel), "test_n": len(test_sel), "limit": args.limit,
                     "max_len": C.MAX_LEN, "max_history": C.HIST_K,
                     "precision": C.PRECISION, "score_batch_size": args.score_batch_size,
                     "bootstrap_n": args.bootstrap_n, "zero_shot": zero_shot,
                     "tau_grid": [TAU_GRID[0], TAU_GRID[-1],
                                  TAU_GRID[1] - TAU_GRID[0]]},
        "task_config": C.TASK["path"],
        "labels": C.TASK["labels"],
        "primary_label": C.TASK["primary_label"],
        "prior": prior,
        "dev_gold": dict(Counter(gold[k] for k in dev_sel)),
        "adapter_root": "none" if zero_shot else str(adapter_root),
        "adapter_e1": "none" if zero_shot else str(e1_dir),
        "adapter_e2": "none" if zero_shot else str(e2_dir),
        "tag": tag,
        "single_adapter": single,
    }
    for ep in arms:
        if not zero_shot:
            model.set_adapter(ep)
        rows = collect(model, tok, ds["features"], dev_sel, "dev%s_%s" % (tag, ep), out_dir,
                       args.score_batch_size)
        best, curve = fit_tau(rows, gold, prior, ep)
        report[ep] = {"tau": best["tau"], "dev": best, "curve": curve}
    pick = max(arms, key=lambda e: report[e]["dev"]["macro_f1"])
    report["pick"] = pick
    print("picked epoch %s" % pick, flush=True)

    if not zero_shot:
        model.set_adapter(pick)
    rows = collect(model, tok, ds["features"], test_sel, "test%s_%s" % (tag, pick), out_dir,
                   args.score_batch_size)
    tau = report[pick]["tau"]
    bias = {lab: tau * math.log(prior[lab]) for lab in C.TASK["labels"]}
    m_adj, pred_adj = C.evaluate_scores(rows, gold, bias)
    m_raw, pred_raw = C.evaluate_scores(rows, gold, {lab: 0.0 for lab in C.TASK["labels"]})
    test_report = {"n": len([k for k in test_sel if k in pred_adj]), "tau": tau, "bias": bias,
                   "model_adj": m_adj, "model_raw": m_raw,
                   "mcnemar_raw_vs_adj": mcnemar(pred_raw, pred_adj, gold)}

    baseline_path = (Path(args.baseline_scores).expanduser().resolve()
                     if args.baseline_scores else ds["paths"]["baseline"])
    if baseline_path.exists():
        base_pred = preds_from_file(baseline_path)
        keys = [k for k in test_sel if k in pred_adj and k in base_pred]
        test_report["baseline_scores"] = str(baseline_path)
        test_report["baseline"] = C.metrics({k: base_pred[k] for k in keys},
                                            {k: gold[k] for k in keys})
        test_report["mcnemar_vs_baseline"] = mcnemar(pred_adj, base_pred, gold)
        test_report["bootstrap_adj_vs_baseline"] = bootstrap(
            pred_adj, base_pred, gold, n=args.bootstrap_n)
    else:
        test_report["baseline"] = {"skipped": "no baseline file"}

    compare_path = (Path(args.compare_scores).expanduser().resolve()
                    if args.compare_scores else ds["paths"]["compare"])
    if compare_path.exists():
        cmp_pred = preds_from_file(compare_path)
        keys = [k for k in test_sel if k in pred_adj and k in cmp_pred]
        test_report["compare_scores"] = str(compare_path)
        test_report["compare"] = C.metrics({k: cmp_pred[k] for k in keys},
                                           {k: gold[k] for k in keys})
        test_report["mcnemar_vs_compare"] = mcnemar(pred_adj, cmp_pred, gold)
        test_report["bootstrap_adj_vs_compare"] = bootstrap(
            pred_adj, cmp_pred, gold, n=args.bootstrap_n)
    else:
        test_report["compare"] = {"skipped": "no compare file"}

    report["test"] = test_report
    (out_dir / ("la2_report%s.json" % tag)).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / ("la2_run_config%s.json" % tag)).write_text(
        json.dumps({"model_dir": str(C.MODEL_DIR), "precision": C.PRECISION,
                    "max_len": C.MAX_LEN, "max_history": C.HIST_K,
                    "dev_n": len(dev_sel), "test_n": len(test_sel), "limit": args.limit,
                    "score_batch_size": args.score_batch_size,
                    "bootstrap_n": args.bootstrap_n, "tag": tag}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(json.dumps({
        "pick": pick, "tau": tau, "test_n": test_report["n"],
        "model_adj": [m_adj["acc"], m_adj["macro_f1"], m_adj["primary_class_share"]],
        "model_raw": [m_raw["acc"], m_raw["macro_f1"], m_raw["primary_class_share"]],
        "baseline": ([test_report["baseline"]["acc"], test_report["baseline"]["macro_f1"]]
                     if "acc" in test_report["baseline"] else "skipped"),
        "mcnemar_vs_baseline_p": test_report.get("mcnemar_vs_baseline", {}).get("p"),
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
