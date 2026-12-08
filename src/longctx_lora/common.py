"""Shared mechanics: task config, prompt construction, model loading, LoRA, losses.

Nothing task specific lives here. A run is described by a JSON task config that
names the classes, the prompt templates and the field mapping; this module only
knows "one query with a list of history items" and "one short answer string".
"""
import hashlib
import json
import os
import re
import warnings
from pathlib import Path

DEFAULT_MAX_LEN = 3584
DEFAULT_MAX_HISTORY = 24
DEFAULT_ATTN_IMPL = "sdpa"

MAX_LEN = DEFAULT_MAX_LEN
HIST_K = DEFAULT_MAX_HISTORY
DEVICE = os.environ.get("LONGCTX_DEVICE", "cuda:0")
PRECISION = os.environ.get("LONGCTX_PRECISION", "4bit")
ATTN_IMPL = os.environ.get("LONGCTX_ATTN_IMPL", DEFAULT_ATTN_IMPL)
SEED = int(os.environ.get("LONGCTX_SEED", "0"))
TAG = ""
MODEL_DIR = None
DATA_DIR = None
OUTPUT_DIR = None
TASK = {}
IS_CONDITIONAL = None

REQUIRED_KEYS = ("labels", "system_prompt", "user_template", "answer_template")
FILE_DEFAULTS = {
    "features": "features.jsonl",
    "labels": "labels.jsonl",
    "split": "split.json",
    "baseline": "baseline_scores.jsonl",
    "compare": "compare_scores.jsonl",
}


# ---------------------------------------------------------------- task config


def _require(cond, msg):
    if not cond:
        raise SystemExit("task config: " + msg)


def load_task_config(path):
    """Read and validate a task config; unknown keys are kept under "raw"."""
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise SystemExit("task config not found: %s" % path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    for name in REQUIRED_KEYS:
        _require(name in raw, "missing key %r in %s" % (name, path))
    labels = raw["labels"]
    _require(isinstance(labels, list) and len(labels) >= 2, "labels must list >= 2 classes")
    _require(all(isinstance(x, str) and x for x in labels), "labels must be non-empty strings")
    _require(len(set(labels)) == len(labels), "labels must be unique")
    _require("{question}" in raw["user_template"], "user_template needs a {question} slot")
    _require("{label}" in raw["answer_template"], "answer_template needs a {label} slot")
    primary = raw.get("primary_label") or labels[0]
    _require(primary in labels, "primary_label %r is not in labels" % (primary,))
    return {
        "path": str(path),
        "labels": list(labels),
        "primary_label": primary,
        "system_prompt": raw["system_prompt"],
        "user_template": raw["user_template"],
        "answer_template": raw["answer_template"],
        "history_field": raw.get("history_field", "history_info"),
        "query_field": raw.get("query_field", "question_info"),
        "label_field": raw.get("label_field", "label"),
        "id_field": raw.get("id_field", "_key"),
        "history_separator": raw.get("history_separator", "\n"),
        "chat_template_kwargs": dict(raw.get("chat_template_kwargs") or {}),
        "short_names": dict(raw.get("short_names") or {}),
        "prefix_normalize": raw.get("prefix_normalize"),
        "expected_counts": dict(raw.get("expected_counts") or {}),
        "expected_model_type": raw.get("expected_model_type"),
        "key_fields": list(raw.get("key_fields") or []),
        "files": dict(FILE_DEFAULTS, **(raw.get("files") or {})),
        "raw": raw,
    }


def apply_task(args):
    """Bind the CLI --task_config to the module state."""
    global TASK
    if not getattr(args, "task_config", None):
        raise SystemExit("--task_config <path> is required")
    TASK = load_task_config(args.task_config)
    return TASK


def short(label):
    return (TASK.get("short_names") or {}).get(label, label)


def answer_text(label):
    return _fill(TASK["answer_template"], label=label)


_PLACEHOLDER = re.compile(r"\{(n|history|question|label)\}")


def _fill(template, **values):
    """Single pass so inserted text is never re-scanned for placeholders."""
    return _PLACEHOLDER.sub(lambda m: str(values.get(m.group(1), m.group(0))), template)


# ---------------------------------------------------------------- CLI + state


def add_common_args(ap, default_max_len=None, default_max_history=None):
    ap.add_argument("--task_config", "--task-config", dest="task_config", default=None,
                    help="Path to the task config JSON (required).")
    ap.add_argument("--model_dir", "--model-dir", dest="model_dir", default=None,
                    help="Local model directory or snapshot path (required for model work).")
    ap.add_argument("--data_dir", "--data-dir", dest="data_dir", default=None,
                    help="Directory holding features/labels/split (default: ./data).")
    ap.add_argument("--output_dir", "--output-dir", dest="output_dir", default=None,
                    help="Where adapters, scores and reports are written.")
    ap.add_argument(
        "--max_len", "--max-len", dest="max_len", type=int,
        default=DEFAULT_MAX_LEN if default_max_len is None else default_max_len,
        help="Token budget for one training/scoring sequence.",
    )
    ap.add_argument(
        "--max_history", "--max-history", dest="max_history", type=int,
        default=DEFAULT_MAX_HISTORY if default_max_history is None else default_max_history,
        help="History items considered before truncation (<=0 means unlimited).",
    )
    ap.add_argument("--device", default=None, help="Torch device, e.g. cuda:0 or cpu.")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--tag", default=None, help="Suffix for output file names.")
    ap.add_argument(
        "--attn_impl", "--attn-impl", dest="attn_impl",
        choices=["sdpa", "eager", "flash_attention_2"], default=None,
    )
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--bf16_lora", "--bf16-lora", dest="bf16_lora", action="store_true",
                       help="Native BF16 weights plus LoRA (default when 4-bit is off).")
    group.add_argument(
        "--load_in_4bit", "--load-in-4bit", "--quant", dest="load_in_4bit", action="store_true",
        help="NF4 weights plus LoRA (default).",
    )
    return ap


def configure(args):
    global MODEL_DIR, DATA_DIR, OUTPUT_DIR, MAX_LEN, HIST_K
    global DEVICE, PRECISION, ATTN_IMPL, SEED, TAG
    if getattr(args, "model_dir", None):
        MODEL_DIR = Path(args.model_dir).expanduser().resolve()
    if getattr(args, "data_dir", None):
        DATA_DIR = Path(args.data_dir).expanduser().resolve()
    if getattr(args, "output_dir", None):
        OUTPUT_DIR = Path(args.output_dir).expanduser().resolve()
    if getattr(args, "max_len", None) is not None:
        MAX_LEN = args.max_len
    if getattr(args, "max_history", None) is not None:
        HIST_K = args.max_history
    if getattr(args, "device", None):
        DEVICE = args.device
    if getattr(args, "seed", None) is not None:
        SEED = args.seed
    if getattr(args, "tag", None) is not None:
        TAG = args.tag
    if getattr(args, "attn_impl", None):
        ATTN_IMPL = args.attn_impl
    if getattr(args, "bf16_lora", False):
        PRECISION = "bf16"
    elif getattr(args, "load_in_4bit", False):
        PRECISION = "4bit"


def require_model_dir():
    if MODEL_DIR is None:
        raise SystemExit("--model_dir is required (local snapshot of the backbone)")
    return MODEL_DIR


def torch_device():
    return DEVICE


def _device_map_value():
    if DEVICE.startswith("cpu"):
        return "cpu"
    return int(DEVICE.split(":")[1]) if ":" in DEVICE else 0


# ---------------------------------------------------------------- jsonl + keys


def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def row_key(row):
    """Reproduce the frozen record key, when the config declares key_fields.

    All but the last field are joined verbatim; the last one is hashed. For
    ["uid", "query"] this yields "uid||sha256(query)", which survives edits to
    the other fields.
    """
    fields = TASK.get("key_fields") or []
    if not fields:
        return None
    head = [str(row.get(f, "")) for f in fields[:-1]]
    tail = hashlib.sha256(str(row.get(fields[-1], "")).encode()).hexdigest()
    return "||".join(head + [tail])


def norm_prefix(text, length=120):
    pattern = TASK.get("prefix_normalize")
    if pattern:
        text = re.sub(pattern, "", text or "")
    return re.sub(r"\s+", "", text or "")[:length]


# ---------------------------------------------------------------- dataset


def dataset_paths(data_dir=None):
    base = Path(data_dir or DATA_DIR or "data").expanduser().resolve()
    files = TASK.get("files") or FILE_DEFAULTS
    return {name: base / files[name] for name in FILE_DEFAULTS}


def load_dataset(data_dir=None, require_split=True):
    paths = dataset_paths(data_dir)
    for name in ("features", "labels"):
        if not paths[name].exists():
            raise SystemExit("missing %s file: %s" % (name, paths[name]))
    id_field = TASK.get("id_field", "_key")
    features = {r[id_field]: r for r in read_jsonl(paths["features"])}
    labels = {r[id_field]: r for r in read_jsonl(paths["labels"])}
    split = {}
    if paths["split"].exists():
        split = json.loads(paths["split"].read_text(encoding="utf-8"))
    elif require_split:
        raise SystemExit("missing split file: %s" % paths["split"])
    for name in ("train", "dev", "test"):
        split[name] = list(split.get(name) or [])
    return {"paths": paths, "features": features, "labels": labels, "split": split,
            "id_field": id_field}


def label_of(labels_row):
    return str(labels_row[TASK["label_field"]])


def gold_of(ds, keys):
    return {k: label_of(ds["labels"][k]) for k in keys if k in ds["labels"]}


def verify_split(ds, strict_counts=True):
    """Check counts, coverage and the disjointness contract of the split."""
    errors, notes = [], []
    split, features, labels = ds["split"], ds["features"], ds["labels"]
    expected = TASK.get("expected_counts") or {}
    query_field = TASK["query_field"]
    names = ["train", "dev", "test"]
    for name in names:
        rows = split[name]
        if strict_counts and name in expected and len(rows) != int(expected[name]):
            errors.append("%s count=%d, expected %d" % (name, len(rows), int(expected[name])))
        missing = [k for k in rows if k not in features or k not in labels]
        if missing:
            errors.append("%s keys missing from features/labels: %d" % (name, len(missing)))
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if set(split[a]) & set(split[b]):
                errors.append("%s/%s record overlap" % (a, b))
            qa = {features[k].get(query_field) for k in split[a] if k in features}
            qb = {features[k].get(query_field) for k in split[b] if k in features}
            if qa & qb:
                errors.append("%s/%s full query overlap: %d" % (a, b, len(qa & qb)))
    prefix = {name: {norm_prefix(features[k].get(query_field)) for k in split[name]
                     if k in features} for name in names}
    collisions = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            n = len(prefix[a] & prefix[b])
            if n:
                collisions["%s/%s" % (a, b)] = n
                notes.append("120-char prefix collisions %s/%s: %d" % (a, b, n))
    if TASK.get("key_fields"):
        id_field = ds["id_field"]
        bad = [r[id_field] for r in features.values() if r.get(id_field) != row_key(r)]
        if bad:
            errors.append("feature key mismatch: %d" % len(bad))
    return {"errors": errors, "warnings": notes, "prefix_collisions": collisions}


# ---------------------------------------------------------------- prompt build


def raw_tokenizer(tok):
    return getattr(tok, "tokenizer", tok)


def render_chat(tok, msgs):
    kwargs = dict(TASK.get("chat_template_kwargs") or {})
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kwargs)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def count_tokens(tok, text):
    ids = raw_tokenizer(tok)(text)["input_ids"]
    return len(ids[0]) if ids and isinstance(ids[0], list) else len(ids)


HIST_FLOOR = 4
HIST_BOUNDARY_SCAN = 8     # max extra suffixes probed above the bisect result
HIST_BOUNDARY_SLACK = 8    # tokens; a wider overshoot cannot flip on re-tokenisation


def render_history_prompt(tok, row, hist, kept):
    """Render the chat prompt keeping the newest "kept" items of "hist"."""
    part = hist[len(hist) - kept:] if kept else []
    user = _fill(
        TASK["user_template"], n=kept,
        history=TASK["history_separator"].join(part),
        question=str(row[TASK["query_field"]]),
    )
    msgs = [{"role": "system", "content": TASK["system_prompt"]},
            {"role": "user", "content": user}]
    text = render_chat(tok, msgs)
    return text, count_tokens(tok, text), kept


def warn_prompt_overflow(row, kept, n):
    warnings.warn(
        "prompt still exceeds MAX_LEN=%d with %d history items (id=%s); "
        "pack may fail" % (MAX_LEN, kept, row.get(TASK.get("id_field", "_key"), "?")),
        RuntimeWarning, stacklevel=3,
    )


def build_prompt(tok, row, k=None):
    """Keep the longest history suffix that fits MAX_LEN, found by binary search.

    A linear drop-one scan re-renders every suffix; token count is monotone in
    the kept count, so bisect it instead. Tie-break upward over a few candidates
    because BPE boundaries can make the count non-monotone by a few tokens right
    at the cut.
    """
    if k is None:
        k = HIST_K
    history = row.get(TASK["history_field"]) or []
    hist = list(history) if k <= 0 else list(history[-k:])
    total = len(hist)
    cache = {}

    def measure(kept):
        if kept not in cache:
            cache[kept] = render_history_prompt(tok, row, hist, kept)
        return cache[kept]

    text, n, kept = measure(total)
    if n <= MAX_LEN:
        return text, n, kept
    if total <= HIST_FLOOR:
        warn_prompt_overflow(row, kept, n)
        return text, n, kept

    # Largest fitting suffix by bisection; lo==HIST_FLOOR stays unproven until the
    # loop stops there, which is exactly the "nothing fits" branch of the old scan.
    lo, hi = HIST_FLOOR, total - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if measure(mid)[1] <= MAX_LEN:
            lo = mid
        else:
            hi = mid - 1
    if lo == HIST_FLOOR and measure(lo)[1] > MAX_LEN:
        text, n, kept = measure(lo)
        warn_prompt_overflow(row, kept, n)
        return text, n, kept

    # Overshoot of a probed length is cached, so this costs nothing extra unless the
    # bisect never looked one length above its answer.
    cand = lo + 1
    while cand <= min(total - 1, lo + HIST_BOUNDARY_SCAN):
        n_cand = measure(cand)[1]
        if n_cand <= MAX_LEN:
            lo = cand
        elif n_cand - MAX_LEN > HIST_BOUNDARY_SLACK:
            break
        cand += 1
    return measure(lo)


# ---------------------------------------------------------------- metrics


def parse_label(text):
    lowered = (text or "").lower()
    for label in TASK["labels"]:
        if label.lower() in lowered:
            return label
    return ""


def per_class(pred, gold):
    out = {}
    for label in TASK["labels"]:
        tp = sum(1 for k in pred if pred[k] == label and gold[k] == label)
        fp = sum(1 for k in pred if pred[k] == label and gold[k] != label)
        fn = sum(1 for k in pred if pred[k] != label and gold[k] == label)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        out[label] = {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
                      "support": sum(1 for k in gold if gold[k] == label)}
    return out


def metrics(pred, gold):
    keys = [k for k in pred if k in gold]
    n = len(keys)
    if not n:
        return {"n": 0, "acc": 0.0, "macro_f1": 0.0, "per_class": {},
                "pred_dist": {}, "gold_dist": {}, "primary_class_share": 0.0}
    pred_n = {k: pred[k] for k in keys}
    gold_n = {k: gold[k] for k in keys}
    acc = sum(1 for k in keys if pred_n[k] == gold_n[k]) / n
    per = per_class(pred_n, gold_n)
    f1s = [v["f1"] for v in per.values()]
    m = {"n": n, "acc": round(acc, 4), "macro_f1": round(sum(f1s) / len(f1s), 4),
         "per_class": per,
         "pred_dist": {lab: sum(1 for k in keys if pred_n[k] == lab) for lab in TASK["labels"]},
         "gold_dist": {lab: sum(1 for k in keys if gold_n[k] == lab) for lab in TASK["labels"]}}
    m["primary_class_share"] = round(m["pred_dist"][TASK["primary_label"]] / n, 4)
    return m


def argmax_with(scores, bias):
    best, best_v = None, -1e18
    for label in TASK["labels"]:
        v = scores[label] - bias[label]
        if v > best_v:
            best, best_v = label, v
    return best


def evaluate_scores(rows, gold, bias):
    """Turn per-class log-probabilities into predictions, then score them."""
    pred = {r["_key"]: argmax_with(r["scores"], bias) for r in rows}
    g = {r["_key"]: gold[r["_key"]] for r in rows if r["_key"] in gold}
    m = metrics(pred, g)
    return m, pred


# ---------------------------------------------------------------- model


def is_conditional_arch(model_dir=None):
    """True for encoder/decoder classes that wrap a text backbone."""
    global IS_CONDITIONAL
    if model_dir is None and IS_CONDITIONAL is not None:
        return IS_CONDITIONAL
    md = Path(model_dir) if model_dir is not None else MODEL_DIR
    if md is None:
        return bool(IS_CONDITIONAL)
    cfg_path = md / "config.json"
    if not cfg_path.exists():
        return bool(IS_CONDITIONAL)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    archs = cfg.get("architectures") or []
    return any("ConditionalGeneration" in a for a in archs) or bool(cfg.get("text_config"))


def model_config(model_dir=None):
    md = Path(model_dir) if model_dir is not None else require_model_dir()
    cfg_path = md / "config.json"
    if not cfg_path.exists():
        raise SystemExit("missing model config: %s" % cfg_path)
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def _conditional_class():
    import transformers
    for name in ("Qwen3_5ForConditionalGeneration", "AutoModelForImageTextToText", "AutoModel"):
        cls = getattr(transformers, name, None)
        if cls is not None:
            return cls
    return None


def load_model(quant=True):
    """Load the backbone for inference; quant selects NF4, False keeps BF16."""
    global IS_CONDITIONAL
    import torch
    model_dir = require_model_dir()
    if quant and DEVICE.startswith("cpu"):
        raise SystemExit("4-bit loading needs a CUDA device; use --bf16_lora for CPU")
    IS_CONDITIONAL = is_conditional_arch(model_dir)
    if IS_CONDITIONAL:
        from transformers import AutoTokenizer
        cls = _conditional_class()
        tok = AutoTokenizer.from_pretrained(str(model_dir))
        template_path = model_dir / "chat_template.jinja"
        if not tok.chat_template and template_path.exists():
            tok.chat_template = template_path.read_text(encoding="utf-8")

        # transformers 5.x's bnb integration can leave Linear4bit modules with plain
        # bf16 weights on these classes, so quantize by hand instead of passing a
        # quantization_config.
        model = cls.from_pretrained(
            str(model_dir), dtype=torch.bfloat16, low_cpu_mem_usage=True,
            attn_implementation=ATTN_IMPL)
        if quant:
            quantize_4bit_inplace(model)
        model.to(DEVICE)
        model.eval()
        return tok, model

    from transformers import AutoModelForCausalLM, AutoTokenizer
    kwargs = dict(device_map={"": _device_map_value()}, torch_dtype=torch.bfloat16,
                  low_cpu_mem_usage=True, attn_implementation=ATTN_IMPL)
    if quant:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), **kwargs)
    model.eval()
    return tok, model


def quantize_4bit_inplace(model, skip_suffix="lm_head"):
    """Replace nn.Linear with NF4 Linear4bit in place, keeping the head in BF16."""
    import torch
    import bitsandbytes as bnb

    def walk(module):
        for name, child in list(module.named_children()):
            if isinstance(child, torch.nn.Linear) and not name.endswith(skip_suffix):
                new = bnb.nn.Linear4bit(
                    child.in_features, child.out_features, bias=child.bias is not None,
                    compute_dtype=torch.bfloat16, quant_type="nf4",
                    quant_storage=torch.bfloat16, device="cpu")
                new.weight = bnb.nn.Params4bit(
                    child.weight.data.clone(), requires_grad=False, quant_type="nf4",
                    quant_storage=torch.bfloat16)
                if child.bias is not None:
                    new.bias = torch.nn.Parameter(child.bias.data.clone(), requires_grad=False)
                setattr(module, name, new)
            else:
                walk(child)

    walk(model)
    return model


def base_model(model):
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def backbone_parts(model):
    base = base_model(model)
    if is_conditional_arch():
        return base.model.language_model, base.get_output_embeddings()
    return base.model, base.get_output_embeddings()


def enable_gradient_checkpointing(model):
    """Enable checkpointing after PEFT wrapping and verify the text backbone too."""
    base = base_model(model)
    if hasattr(base, "config"):
        base.config.use_cache = False
    kwargs = {"use_reentrant": False}
    if hasattr(base, "activation_checkpointing_enable"):
        base.activation_checkpointing_enable(activation_checkpointing_kwargs=kwargs)
    elif hasattr(base, "gradient_checkpointing_enable"):
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kwargs)
    else:
        raise RuntimeError("%s does not support gradient checkpointing" % type(base).__name__)
    if hasattr(base, "enable_input_require_grads"):
        base.enable_input_require_grads()
    return base


def disable_gradient_checkpointing(model):
    base = base_model(model)
    if hasattr(base, "activation_checkpointing_disable"):
        base.activation_checkpointing_disable()
    elif hasattr(base, "gradient_checkpointing_disable"):
        base.gradient_checkpointing_disable()


def gradient_checkpointing_status(model):
    body, _ = backbone_parts(model)
    modules = [m for m in body.modules() if hasattr(m, "gradient_checkpointing")]
    return {
        "body": bool(getattr(body, "gradient_checkpointing", False)),
        "layers": len(modules),
        "enabled_layers": sum(1 for m in modules if m.gradient_checkpointing),
        "checkpoint_func": all(hasattr(m, "_gradient_checkpointing_func") for m in modules),
    }


def bf16_autocast():
    """Keep fp32 norms/head from making the whole activation graph fp32."""
    import contextlib
    import torch
    if DEVICE.startswith("cuda") and torch.cuda.is_available():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def attach_lora(model, quant=True, r=16):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    if quant:
        # The manual NF4 path never sets is_loaded_in_4bit, so the PEFT
        # use_gradient_checkpointing flag is a no-op here; enable it below.
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        # PEFT upcasts every frozen weight to fp32. With a tied embedding matrix the
        # vocabulary table alone then holds twice its BF16 footprint. Only the large
        # frozen matrices go back, which is bit exact because they were loaded in BF16.
        # Small layers (norms) keep the upcast: they cost little and stay fp32 in the
        # forward pass, where the extra headroom helps.
        import torch
        for param in model.parameters():
            if param.dtype == torch.float32 and not param.requires_grad and param.numel() > 1_000_000:
                param.data = param.data.to(torch.bfloat16)
    cfg = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05, bias="none",
                     task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    enable_gradient_checkpointing(model)
    model.print_trainable_parameters()
    return model


def completion_loss(model, ids, prompt_len):
    """CE only on the answer span: the head runs on the last len(answer) states."""
    import torch.nn.functional as F
    body, head = backbone_parts(model)
    with bf16_autocast():
        hidden = body(input_ids=ids, use_cache=False).last_hidden_state[:, prompt_len - 1:-1]
        logits = head(hidden).float()
    target = ids[:, prompt_len:]
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), target.reshape(-1))
