#!/usr/bin/env bash
# One command for a full run: fetch the backbone, train, evaluate, pack.
#
# Model weights come from the official hub only; set none of the mirror
# variables, the script clears them before calling the hub client.
#
# Usage:
#   bash scripts/run_exp.sh --preset 8k --model-id <org/repo> --name my-run
#   bash scripts/run_exp.sh --preset 9b-4bit --model-dir models/<name>
set -euo pipefail

# Variable-length batches fragment the caching allocator; one expandable pool instead.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

PRESET=""
MODEL_ID=""
MODEL_DIR=""
TASK_CONFIG=""
DATA_DIR="data"
VENV=".venv-gpu"
OUT_ROOT="runs"
NAME=""
EPOCHS="2"
ACCUM="8"
LR="1e-4"
LORA_R="16"
TRAIN_ROWS="0"
BASELINE=""
COMPARE=""
SCORE_BATCH=""
SKIP_FETCH=0
PAD_MODE="dynamic"
SAVE_ON_CPU=0

usage() {
  cat <<'USAGE'
run_exp.sh -- prepare, train, evaluate and pack one experiment

  --preset NAME       8k | 16k | 26k | 9b-4bit | 9b-4bit-16k | 9b-4bit-26k (required)
  --model-id REPO     hub repository to download (or pass --model-dir)
  --model-dir DIR     use a local model directory instead of downloading
  --task-config FILE  task config (default: <data-dir>/task_config.json)
  --data-dir DIR      data directory (default: data)
  --name NAME         run name; defaults to <preset>-<timestamp>
  --out DIR           output root (default: runs)
  --epochs N          epochs (default: 2)
  --accum N           gradient accumulation (default: 8)
  --lr X              learning rate (default: 1e-4)
  --lora-r N          LoRA rank (default: 16)
  --train-rows N      proportional subsample, 0 = all rows (default: 0)
  --baseline FILE     prediction/score file for the paired comparison
  --compare FILE      second score file for the paired comparison
  --score-batch N     candidate answers per forward pass (default: preset)
  --pad-mode MODE     fixed | dynamic (default: dynamic)
  --save-on-cpu       keep the loss graph in CPU pinned memory (low-VRAM fallback)
  --venv DIR          virtualenv (default: .venv-gpu)
  -h, --help          this text

Presets set the token budget, precision and scoring batch:
  8k          8192 tokens, BF16
  16k         16384 tokens, BF16
  26k         26000 tokens, BF16
  9b-4bit     8192 tokens, NF4
  9b-4bit-16k 16384 tokens, NF4
  9b-4bit-26k 26000 tokens, NF4

The environment honours an inherited PYTORCH_CUDA_ALLOC_CONF; when unset this
script exports expandable_segments:True.
USAGE
}

while [ $# -gt 0 ]; do
  case "$1" in
    --preset) PRESET="$2"; shift 2 ;;
    --model-id) MODEL_ID="$2"; shift 2 ;;
    --model-dir) MODEL_DIR="$2"; SKIP_FETCH=1; shift 2 ;;
    --task-config) TASK_CONFIG="$2"; shift 2 ;;
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --name) NAME="$2"; shift 2 ;;
    --out) OUT_ROOT="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --accum) ACCUM="$2"; shift 2 ;;
    --lr) LR="$2"; shift 2 ;;
    --lora-r) LORA_R="$2"; shift 2 ;;
    --train-rows) TRAIN_ROWS="$2"; shift 2 ;;
    --baseline) BASELINE="$2"; shift 2 ;;
    --compare) COMPARE="$2"; shift 2 ;;
    --score-batch) SCORE_BATCH="$2"; shift 2 ;;
    --pad-mode) PAD_MODE="$2"; shift 2 ;;
    --save-on-cpu) SAVE_ON_CPU=1; shift ;;
    --venv) VENV="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$PRESET" in
  8k) MAX_LEN="8192"; PRECISION_FLAG="bf16_lora"; DEFAULT_BATCH="1" ;;
  16k) MAX_LEN="16384"; PRECISION_FLAG="bf16_lora"; DEFAULT_BATCH="1" ;;
  26k) MAX_LEN="26000"; PRECISION_FLAG="bf16_lora"; DEFAULT_BATCH="1" ;;
  9b-4bit) MAX_LEN="8192"; PRECISION_FLAG="load_in_4bit"; DEFAULT_BATCH="1" ;;
  9b-4bit-16k) MAX_LEN="16384"; PRECISION_FLAG="load_in_4bit"; DEFAULT_BATCH="1" ;;
  9b-4bit-26k) MAX_LEN="26000"; PRECISION_FLAG="load_in_4bit"; DEFAULT_BATCH="1" ;;
  *) echo "error: --preset must be one of 8k, 16k, 26k, 9b-4bit, 9b-4bit-16k, 9b-4bit-26k" >&2
     exit 2 ;;
esac
if [ -z "$SCORE_BATCH" ]; then SCORE_BATCH="$DEFAULT_BATCH"; fi
if [ -z "$TASK_CONFIG" ]; then TASK_CONFIG="$DATA_DIR/task_config.json"; fi
if [ -z "$NAME" ]; then NAME="$PRESET-$(date +%Y%m%d-%H%M%S)"; fi

PY="$VENV/bin/python"
if [ ! -x "$PY" ]; then PY="$VENV/Scripts/python.exe"; fi
if [ ! -x "$PY" ]; then
  echo "error: no interpreter in $VENV; run scripts/setup_env.sh first" >&2
  exit 2
fi

export PYTHONPATH="src"
export TOKENIZERS_PARALLELISM="false"
export HF_HUB_DISABLE_TELEMETRY=1
unset HF_ENDPOINT 2>/dev/null || true
unset HF_HUB_ENDPOINT 2>/dev/null || true

RUN_DIR="$OUT_ROOT/$NAME"
mkdir -p "$RUN_DIR"

if [ "$SKIP_FETCH" = 1 ] && [ -z "$MODEL_DIR" ]; then
  echo "error: --model-dir needs a path" >&2
  exit 2
fi

if [ "$SKIP_FETCH" = 0 ]; then
  if [ -z "$MODEL_ID" ]; then
    echo "error: pass --model-id <org/repo> or --model-dir <path>" >&2
    exit 2
  fi
  MODEL_DIR="models/$(printf '%s' "$MODEL_ID" | tr '/' '_')"
  echo "== fetching $MODEL_ID from huggingface.co -> $MODEL_DIR"
  "$PY" - "$MODEL_ID" "$MODEL_DIR" <<'PYCODE'
import sys
from huggingface_hub import snapshot_download
repo, dest = sys.argv[1], sys.argv[2]
path = snapshot_download(repo_id=repo, local_dir=dest)
print("snapshot:", path)
PYCODE
fi

echo "== run $NAME | preset $PRESET | max_len $MAX_LEN | $PRECISION_FLAG | pad $PAD_MODE"
TRAIN_EXTRA=""
if [ "$SAVE_ON_CPU" = 1 ]; then TRAIN_EXTRA="--save_on_cpu"; fi
echo "== train"
# shellcheck disable=SC2086
"$PY" -m longctx_lora.train \
  --task_config "$TASK_CONFIG" \
  --model_dir "$MODEL_DIR" \
  --data_dir "$DATA_DIR" \
  --output_dir "$RUN_DIR" \
  --max_len "$MAX_LEN" \
  --max_history 0 \
  --pad_mode "$PAD_MODE" \
  $TRAIN_EXTRA \
  --epochs "$EPOCHS" \
  --accum "$ACCUM" \
  --lr "$LR" \
  --lora_r "$LORA_R" \
  --train_rows "$TRAIN_ROWS" \
  --eval_split dev \
  "--$PRECISION_FLAG" \
  > "$RUN_DIR/train.log" 2>&1
tail -n 3 "$RUN_DIR/train.log"

echo "== evaluate"
EVAL_EXTRA=""
if [ -n "$BASELINE" ]; then EVAL_EXTRA="$EVAL_EXTRA --baseline_scores $BASELINE"; fi
if [ -n "$COMPARE" ]; then EVAL_EXTRA="$EVAL_EXTRA --compare_scores $COMPARE"; fi
# shellcheck disable=SC2086
"$PY" -m longctx_lora.eval_la \
  --task_config "$TASK_CONFIG" \
  --run_dir "$RUN_DIR" \
  --data_dir "$DATA_DIR" \
  --score_batch_size "$SCORE_BATCH" \
  "--$PRECISION_FLAG" \
  $EVAL_EXTRA \
  > "$RUN_DIR/eval.log" 2>&1
tail -n 1 "$RUN_DIR/eval.log"

echo "== pack"
"$PY" -m longctx_lora.pack_results --run_dir "$RUN_DIR" --exp "$NAME"
echo
echo "done: $RUN_DIR"
