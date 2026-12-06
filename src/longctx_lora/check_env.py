"""Read-only environment and data contract check.

Prints one JSON object and exits non-zero when a hard contract fails. Nothing is
written, no model is loaded, so it is safe to run before a long job.
"""
import argparse
import json
import sys
from pathlib import Path

from . import common as C


def check_torch(args, summary, errors):
    try:
        import torch
    except Exception as exc:
        summary["torch_error"] = repr(exc)
        if args.require_gpu:
            errors.append("torch import failed: %r" % (exc,))
        return
    summary["torch"] = torch.__version__
    summary["cuda_available"] = bool(torch.cuda.is_available())
    if not torch.cuda.is_available():
        summary["bf16_supported"] = False
        if args.require_gpu:
            errors.append("CUDA is not available")
        return
    index = 0 if args.device in (None, "cuda", "cuda:0") else int(args.device.split(":")[1])
    props = torch.cuda.get_device_properties(index)
    vram = props.total_memory / 2 ** 30
    summary.update({
        "gpu": props.name,
        "vram_gb": round(vram, 2),
        "cuda_capability": list(torch.cuda.get_device_capability(index)),
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
    })
    if args.min_vram_gb and vram < args.min_vram_gb:
        errors.append("VRAM %.2f GiB < %.2f GiB" % (vram, args.min_vram_gb))
    if not summary["bf16_supported"]:
        errors.append("GPU does not support bfloat16")
    if args.expect_capability:
        want = [int(x) for x in args.expect_capability.split(".")]
        have = summary["cuda_capability"]
        if have[: len(want)] != want[: len(have)]:
            summary["capability_note"] = "expected %s, have %s" % (want, have)


def check_model(args, summary, errors, warnings_):
    if not args.model_dir:
        return
    model_dir = Path(args.model_dir).expanduser().resolve()
    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        errors.append("missing model config: %s" % cfg_path)
        return
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    text_cfg = cfg.get("text_config") or {}
    layer_types = text_cfg.get("layer_types") or []
    info = {
        "architectures": cfg.get("architectures"),
        "model_type": cfg.get("model_type"),
        "text_model_type": text_cfg.get("model_type"),
        "num_hidden_layers": text_cfg.get("num_hidden_layers"),
        "linear_layers": sum(1 for x in layer_types if x == "linear_attention"),
        "full_attention_layers": sum(1 for x in layer_types if x == "full_attention"),
        "max_position_embeddings": text_cfg.get("max_position_embeddings"),
        "has_vision_config": bool(cfg.get("vision_config")),
        "conditional_arch": C.is_conditional_arch(model_dir),
    }
    if layer_types and info["linear_layers"] + info["full_attention_layers"] != len(layer_types):
        errors.append("unexpected layer_types entries")
    expected = (C.TASK.get("expected_model_type") or args.expect_model_type or "").strip()
    if expected and info["model_type"] != expected and info["text_model_type"] != expected:
        errors.append("model_type %r is not %r" % (info["model_type"], expected))
    weights = sorted(model_dir.glob("*.safetensors")) + sorted(model_dir.glob("*.bin"))
    info["weight_files"] = len(weights)
    info["weight_bytes"] = sum(p.stat().st_size for p in weights)
    if not weights:
        warnings_.append("no weight file found in %s" % model_dir)
    summary["model"] = info


def check_data(args, summary, errors, warnings_):
    paths = C.dataset_paths(args.data_dir)
    missing = [str(p) for p in (paths["features"], paths["labels"], paths["split"])
               if not p.exists()]
    if missing:
        errors.extend("missing file: %s" % p for p in missing)
        return
    ds = C.load_dataset(args.data_dir)
    report = C.verify_split(ds, strict_counts=not args.lenient_counts)
    errors.extend(report["errors"])
    warnings_.extend(report["warnings"])
    counts = {name: len(rows) for name, rows in ds["split"].items()}
    summary["data"] = {
        "dir": str(paths["features"].parent),
        "feature_rows": len(ds["features"]),
        "label_rows": len(ds["labels"]),
        "split": counts,
        "labels": C.TASK["labels"],
        "primary_label": C.TASK["primary_label"],
        "test_gold": {lab: sum(1 for k in ds["split"]["test"]
                              if k in ds["labels"] and C.label_of(ds["labels"][k]) == lab)
                      for lab in C.TASK["labels"]},
        "prefix_collisions": report["prefix_collisions"],
        "optional_files": {name: paths[name].exists() for name in ("baseline", "compare")},
    }


def main():
    ap = argparse.ArgumentParser(
        description="Environment and data contract check for a long-context run.")
    C.add_common_args(ap)
    ap.add_argument("--require_gpu", "--require-gpu", dest="require_gpu", action="store_true")
    ap.add_argument("--min_vram_gb", "--min-vram-gb", dest="min_vram_gb", type=float, default=0.0)
    ap.add_argument("--expect_model_type", "--expect-model-type", dest="expect_model_type",
                    default=None, help="Fail unless the model reports this model_type.")
    ap.add_argument("--expect_capability", "--expect-capability", dest="expect_capability",
                    default=None, help="Informational compute capability, e.g. 12.0.")
    ap.add_argument("--lenient_counts", "--lenient-counts", dest="lenient_counts",
                    action="store_true", help="Do not compare against expected_counts.")
    args = ap.parse_args()

    C.apply_task(args)
    C.configure(args)
    errors, warnings_ = [], []
    summary = {"task_config": C.TASK["path"], "device": args.device or C.DEVICE}
    check_torch(args, summary, errors)
    check_model(args, summary, errors, warnings_)
    check_data(args, summary, errors, warnings_)
    payload = {"ok": not errors, "errors": errors, "warnings": warnings_, "summary": summary}
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
