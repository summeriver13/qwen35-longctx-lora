#!/usr/bin/env bash
# Create an isolated GPU environment for long-context LoRA / QLoRA.
#
# Everything is fetched from the official indexes only:
#   PyPI            https://pypi.org/simple
#   PyTorch wheels  https://download.pytorch.org/whl/<cuda tag>
#   Model weights   https://huggingface.co
# No registry mirror is configured and any inherited mirror variables are
# cleared, so the same script behaves the same from any network.
#
# Usage:
#   bash scripts/setup_env.sh                     # CUDA 12.8 wheels, .venv-gpu
#   bash scripts/setup_env.sh --torch-cuda 13.0
#   bash scripts/setup_env.sh --no-china-mirror   # explicit no-mirror mode
set -euo pipefail

VENV_DIR=".venv-gpu"
PY_VER="3.11"
TORCH_CUDA="cu128"
INSTALL_TORCH=1

usage() {
  cat <<'USAGE'
setup_env.sh -- build the GPU environment from official sources

  --venv DIR          virtualenv location (default: .venv-gpu)
  --python X.Y        interpreter version for the venv (default: 3.11)
  --torch-cuda X.Y    official PyTorch CUDA tag (default: 12.8 -> cu128)
  --skip-torch        reuse an already installed torch build
  --no-china-mirror   alias of --official-only; force official indexes
  --official-only     same as above
  -h, --help          this text

Environment variables are not needed; every option has a flag.
USAGE
}

while [ $# -gt 0 ]; do
  case "$1" in
    --venv) VENV_DIR="$2"; shift 2 ;;
    --python) PY_VER="$2"; shift 2 ;;
    --torch-cuda)
      # 12.8 -> cu128, 13.0 -> cu130
      TORCH_CUDA="cu$(printf '%s' "$2" | tr -d '.')"
      shift 2 ;;
    --skip-torch) INSTALL_TORCH=0; shift ;;
    --no-china-mirror|--official-only) shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

# Official endpoints only, overriding anything inherited from the shell.
export PIP_INDEX_URL="https://pypi.org/simple"
export UV_INDEX_URL="$PIP_INDEX_URL"
export UV_DEFAULT_INDEX="$PIP_INDEX_URL"
unset PIP_EXTRA_INDEX_URL 2>/dev/null || true
unset UV_EXTRA_INDEX_URL 2>/dev/null || true
unset HF_ENDPOINT 2>/dev/null || true
unset HF_HUB_ENDPOINT 2>/dev/null || true
export HF_HUB_DISABLE_TELEMETRY=1

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is not installed." >&2
  echo "install it with: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  exit 1
fi

echo "==> creating $VENV_DIR with python $PY_VER"
uv venv --python "$PY_VER" --allow-existing "$VENV_DIR"

PY="$VENV_DIR/bin/python"
if [ ! -x "$PY" ]; then
  PY="$VENV_DIR/Scripts/python.exe"
fi
if [ ! -x "$PY" ]; then
  echo "no interpreter found inside $VENV_DIR" >&2
  exit 1
fi

if [ "$INSTALL_TORCH" = 1 ]; then
  echo "==> installing torch from https://download.pytorch.org/whl/$TORCH_CUDA"
  uv pip install --python "$PY" --index-url "https://download.pytorch.org/whl/$TORCH_CUDA" torch
else
  echo "==> keeping the existing torch build"
fi

echo "==> installing the model stack from $PIP_INDEX_URL"
uv pip install --python "$PY" \
  "transformers==5.24.1" \
  "peft==0.22.0" \
  "accelerate==1.16.0" \
  "bitsandbytes==0.50.2" \
  "flash-linear-attention" \
  "einops" \
  "huggingface_hub" \
  "safetensors" \
  "sentencepiece" \
  "protobuf" \
  "scipy" \
  "scikit-learn"

echo "==> verifying the CUDA build"
"$PY" - <<'PYCODE'
import sys
import torch
print("torch", torch.__version__, "| built for cuda", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    sys.exit("no CUDA device visible; check the driver and the wheel tag")
index = torch.cuda.current_device()
props = torch.cuda.get_device_properties(index)
major, minor = torch.cuda.get_device_capability(index)
print("gpu", props.name, "| %.2f GiB" % (props.total_memory / 2 ** 30),
      "| capability %d.%d" % (major, minor))
print("bf16 supported:", torch.cuda.is_bf16_supported())
x = torch.randn(16, 16, device="cuda", dtype=torch.bfloat16)
assert (x @ x).isfinite().all()
print("bf16 matmul: ok")
PYCODE

echo
echo "environment ready. activate it with:"
echo "  source $VENV_DIR/bin/activate       # or $VENV_DIR/Scripts/activate on Windows"
echo "then run:"
echo "  bash scripts/smoke.sh --task-config data/task_config.json --model-dir models/<name>"
