#!/usr/bin/env bash
# Two-step sanity check: contract check, then a 2-step run in both precisions.
# Prints peak VRAM and per-step time so the numbers can be compared with the
# budget before committing to a long job.
#
# Usage:
#   bash scripts/smoke.sh --model-dir models/<name> --task-config data/task_config.json
set -euo pipefail

# Two precisions in one process trip fragmentation; keep one expandable pool.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

TASK_CONFIG=""
MODEL_DIR=""
DATA_DIR="data"
VENV=".venv-gpu"
MAX_LEN="8192"
MAX_HIST="0"
MIN_VRAM="8"
OUT_ROOT="runs/smoke"
STEPS="2"
ROWS="8"

usage() {
  cat <<'USAGE'
smoke.sh -- check the environment, then run two 2-step trainings

  --model-dir DIR      local model directory (required)
  --task-config FILE   task config (default: <data-dir>/task_config.json)
  --data-dir DIR       data directory (default: data)
  --venv DIR           virtualenv (default: .venv-gpu)
  --max-len N          token budget for the smoke rows (default: 8192)
  --max-history N      history items considered, 0 = all (default: 0)
  --min-vram-gb N      refuse to run below this VRAM (default: 8)
  --out DIR            output root (default: runs/smoke)
  --steps N            optimizer steps per precision (default: 2)
  --rows N             training rows for the smoke run (default: 8)
  -h, --help           this text
USAGE
}

while [ $# -gt 0 ]; do
  case "$1" in
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --task-config) TASK_CONFIG="$2"; shift 2 ;;
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --venv) VENV="$2"; shift 2 ;;
    --max-len) MAX_LEN="$2"; shift 2 ;;
    --max-history) MAX_HIST="$2"; shift 2 ;;
    --min-vram-gb) MIN_VRAM="$2"; shift 2 ;;
    --out) OUT_ROOT="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --rows) ROWS="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [ -z "$TASK_CONFIG" ]; then TASK_CONFIG="$DATA_DIR/task_config.json"; fi
if [ -z "$MODEL_DIR" ]; then
  echo "error: --model-dir is required" >&2
  usage >&2
  exit 2
fi

PY="$VENV/bin/python"
if [ ! -x "$PY" ]; then PY="$VENV/Scripts/python.exe"; fi
if [ ! -x "$PY" ]; then
  echo "error: no interpreter in $VENV; run scripts/setup_env.sh first" >&2
  exit 2
fi

export PYTHONPATH="src"
export TOKENIZERS_PARALLELISM="false"
unset HF_ENDPOINT 2>/dev/null || true

echo "== step 1/3: environment and data contract"
"$PY" -m longctx_lora.check_env \
  --task-config "$TASK_CONFIG" \
  --data-dir "$DATA_DIR" \
  --model-dir "$MODEL_DIR" \
  --require-gpu \
  --min-vram-gb "$MIN_VRAM"

run_smoke() {
  local flag="$1"
  local name="$2"
  local title="$3"
  local out="$OUT_ROOT/$name"
  mkdir -p "$out"
  echo "== $title"
  if ! "$PY" -m longctx_lora.train \
      --task-config "$TASK_CONFIG" \
      --model-dir "$MODEL_DIR" \
      --data-dir "$DATA_DIR" \
      --output_dir "$out" \
      --max_len "$MAX_LEN" \
      --max_history "$MAX_HIST" \
      --pad_mode dynamic \
      --epochs 1 \
      --accum 1 \
      --lr 1e-4 \
      "--$flag" \
      --train_rows "$ROWS" \
      --eval_split none \
      --max_steps "$STEPS" > "$out/smoke.log" 2>&1
  then
    echo "smoke run failed; last lines of $out/smoke.log:" >&2
    tail -n 40 "$out/smoke.log" >&2
    return 1
  fi
  "$PY" - "$out/run_config.json" <<'PYCODE'
import json
import sys
cfg = json.load(open(sys.argv[1]))
print("   precision=%s peak_vram=%.2f GiB step_time=%.2fs steps=%d"
      % (cfg["precision"], cfg["peak_vram_gb"], cfg["step_time_sec"], cfg["steps"]))
PYCODE
}

run_smoke bf16_lora bf16 "step 2/3: $STEPS steps in BF16"
run_smoke load_in_4bit nf4 "step 3/3: $STEPS steps in NF4"

echo
echo "smoke finished. pick the precision that fits and run scripts/run_exp.sh"
