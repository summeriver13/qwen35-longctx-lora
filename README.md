# longctx-lora

Long-context LoRA / QLoRA training and logit-adjusted evaluation for
history-conditioned classification on any Hugging Face backbone.

The package is deliberately task agnostic: classes, prompts, field names and
split sizes all come from one JSON file (`--task_config`). Nothing about a
particular dataset, paper or result lives in the source.

## What it does

- **Answer-span loss.** Cross entropy is computed only on the answer tokens, so
  a 26k-token prompt and a 2k-token prompt produce the same learning signal.
- **Binary-search history truncation.** A prompt keeps the longest suffix of
  history that fits the token budget. The search is bisected instead of scanned
  one item at a time, with a small upward probe because BPE boundaries can make
  the token count non-monotone by a few tokens right at the cut.
- **Two precisions, same code path.** NF4 weights with a hand-rolled quantizer
  (needed on classes where the library integration leaves plain BF16 modules) or
  native BF16, plus LoRA, gradient checkpointing and BF16 autocast.
- **Frozen weights keep their load dtype.** The k-bit preparation step upcasts
  every frozen weight to fp32; the large frozen matrices are cast back to BF16
  right after, which stops a tied embedding table from holding twice its bytes.
  The round trip is exact because the upcast itself changed no value, and small
  norm layers keep their fp32 copy on purpose.
- **Frozen logit adjustment.** A single temperature is fitted on the dev split
  for macro-F1, then frozen and applied once to the test split; results are
  reported adjusted and unadjusted, with McNemar tests and bootstrap intervals.
- **Mailable result packs.** A size-capped archive with configs, scores and
  reports, a second archive with the selected adapter, and SHA256SUMS.txt.

## Layout

```
src/longctx_lora/
  common.py        task config, prompt build, model load, LoRA, losses, metrics
  train.py         LoRA/QLoRA training loop, per-epoch eval, run_config.json
  eval_la.py       dev-fitted adjustment, frozen test scoring, paired tests
  check_env.py     GPU, model and data contract check (read only)
  pack_results.py  result archives plus checksum verification
configs/task_config.example.json
scripts/
  setup_env.sh          isolated .venv-gpu from official indexes
  smoke.sh              contract check plus two 2-step runs
  run_exp.sh            fetch, train, evaluate, pack
  pre_publish_audit.py  gate against private strings and oversized files
tests/                  prompt-search equivalence and config validation
```

## Requirements

- CUDA GPU. The official PyTorch index ships `sm_90` (H100, L4), `sm_100`
  (B200) and `sm_120` (RTX 50 series, including 5090D) wheels; pick the tag
  that matches the driver, `cu128` or `cu130`.
- [uv](https://docs.astral.sh/uv/) for the environment, Python 3.11.
- Disk: roughly 3x the backbone size plus one adapter per epoch.

## Install

```
bash scripts/setup_env.sh                 # CUDA 12.8 wheels, .venv-gpu
bash scripts/setup_env.sh --torch-cuda 13.0
bash scripts/setup_env.sh --no-china-mirror
```

Sources are pinned to the official ones and every inherited mirror variable is
cleared first:

```
PyPI            https://pypi.org/simple
PyTorch wheels  https://download.pytorch.org/whl/<tag>
Weights         https://huggingface.co
```

`--no-china-mirror` (alias `--official-only`) is accepted so that a shared
shell profile cannot silently redirect a run; it changes nothing else. The
script finishes by printing the torch build, the device, its compute capability
and a BF16 matmul check, and exits non-zero if any of those fail.

## Data

The dataset ships separately as a private archive. It unpacks into `data/`,
which stays out of version control:

```
tar -xzf private_data_pack.tar.gz -C .
```

Resulting layout:

| Path | Contents |
|---|---|
| `data/task_config.json` | classes, prompts, field map, expected split sizes |
| `data/features.jsonl` | one row per record: id, query text, history list |
| `data/labels.jsonl` | one row per record: id and the reference class |
| `data/split.json` | train/dev/test record ids |
| `data/baseline_scores.jsonl` | optional: `{"_key", "pred"}` or `{"_key", "scores"}` |
| `data/compare_scores.jsonl` | optional: a second score file for a paired test |

### Task config

| Key | Meaning |
|---|---|
| `labels` | class names; also the candidate answer strings |
| `primary_label` | class whose predicted share is reported |
| `system_prompt` | system message, used verbatim |
| `user_template` | user message; supports `{n}`, `{history}`, `{question}` |
| `answer_template` | class string to score; must contain `{label}` |
| `history_field`, `query_field` | field names inside `features.jsonl` |
| `label_field`, `id_field` | field names inside `labels.jsonl` / both files |
| `history_separator` | join string for history items (default newline) |
| `chat_template_kwargs` | extra kwargs for the model chat template |
| `key_fields` | optional: how record ids were derived, checked as a contract |
| `prefix_normalize` | optional regex stripped before the near-duplicate check |
| `expected_counts` | optional train/dev/test size contract |
| `expected_model_type` | optional `model_type` the backbone must report |
| `files` | file names inside the data directory |

## Quick start

```
bash scripts/setup_env.sh
tar -xzf private_data_pack.tar.gz -C .
bash scripts/smoke.sh --model-dir models/<backbone>
bash scripts/run_exp.sh --preset 8k --model-id <org/repo> --name 8k-run
```

`smoke.sh` prints the contract report, then peak VRAM and per-step time for
both precisions, so the preset can be chosen from measurements rather than
guesses.

## Commands

```
# contract only
PYTHONPATH=src .venv-gpu/bin/python -m longctx_lora.check_env \
    --task_config data/task_config.json --data_dir data \
    --model_dir models/<backbone> --require-gpu --min-vram-gb 20

# train
PYTHONPATH=src .venv-gpu/bin/python -m longctx_lora.train \
    --task_config data/task_config.json --data_dir data \
    --model_dir models/<backbone> --output_dir runs/my-run \
    --max_len 8192 --max_history 0 --pad_mode dynamic \
    --epochs 2 --accum 8 --lr 1e-4 --lora_r 16 --bf16_lora

# evaluate: fits tau on dev, freezes it, scores test once
PYTHONPATH=src .venv-gpu/bin/python -m longctx_lora.eval_la \
    --task_config data/task_config.json --run_dir runs/my-run \
    --score_batch_size 1

# score the backbone with no adapter at all
PYTHONPATH=src .venv-gpu/bin/python -m longctx_lora.eval_la \
    --task_config data/task_config.json --data_dir data \
    --model_dir models/<backbone> --output_dir runs/zero-shot \
    --zero_shot --max_len 3072 --score_batch_size 1

# pack the result archives
PYTHONPATH=src .venv-gpu/bin/python -m longctx_lora.pack_results \
    --run_dir runs/my-run --exp my-run
```

`--zero_shot` skips adapter loading entirely and scores the backbone weights with
the same dev-fitted tau protocol as an adapter run, so the untuned model becomes
a drop-in baseline arm.

Every command takes `--help`. `run_exp.sh` chains the three stages.

Presets:

| Preset | Budget | Precision | Scoring batch |
|---|---|---|---|
| `8k` | 8192 | BF16 | 1 |
| `16k` | 16384 | BF16 | 1 |
| `26k` | 26000 | BF16 | 1 |
| `9b-4bit` | 8192 | NF4 | 1 |
| `9b-4bit-16k` | 16384 | NF4 | 1 |
| `9b-4bit-26k` | 26000 | NF4 | 1 |

`run_exp.sh` also passes `--pad-mode fixed|dynamic` through to training and
accepts `--save-on-cpu`. Both shell scripts export
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` when the variable is unset,
which keeps variable-length sequences from fragmenting the caching allocator.

### Probing a budget that may not fit

Four rows and two steps are enough to read peak VRAM and per-step time before
committing to a long job:

```
PYTHONPATH=src .venv-gpu/bin/python -m longctx_lora.train \
    --task_config data/task_config.json --data_dir data \
    --model_dir models/<backbone> --output_dir runs/probe \
    --max_len 26000 --max_history 0 --pad_mode fixed --load_in_4bit \
    --train_rows 4 --max_steps 2 --eval_split none
```

Peak VRAM and step time land in `run_config.json`. If the step still does not
fit, add `--save_on_cpu`: the loss graph is rebuilt from CPU pinned memory
during backward, so activations live off the card. It is off by default, costs
step time, and changes neither the weights nor the loss arithmetic.

## Outputs

`runs/<name>/` after a full run:

| File | Contents |
|---|---|
| `run_config.json` | every training argument plus VRAM, step time, steps |
| `train_manifest.jsonl` | per-row prompt/answer tokens and history kept |
| `adapter_e1`, `adapter_e2` | LoRA adapters, one per epoch |
| `metrics_e*.json`, `preds_e*.jsonl` | per-epoch dev predictions |
| `la_scores_*.jsonl` | per-class log-probabilities per row |
| `la2_report*.json` | protocol, tau curve, adjusted/unadjusted metrics, tests |
| `train.log`, `eval.log` | stdout of each stage |

`pack_results.py` writes:

- `result_<exp>_lite.tar.gz` - configs, reports, scores and logs (capped at 2 MiB)
- `result_<exp>_adapter.tar.gz` - the epoch dev selection picked
- `SHA256SUMS.txt` - hashes of both; `--verify` re-checks them

## Tests and gate

```
PYTHONPATH=src .venv-gpu/bin/python -m unittest discover -s tests -v
python scripts/pre_publish_audit.py
```

The unit tests need no GPU and no model: they check that the bisected history
search returns exactly what a linear scan returns, and that the task config
contract is enforced. The audit script fails on private strings, machine paths,
credential-shaped tokens, local secrets files and anything above 1 MiB.

## Troubleshooting

- **CUDA out of memory at 8k.** Lower `--max_len`, switch to
  `--load_in_4bit`, keep `--score_batch_size 1`, and make sure no other
  process holds the GPU. For a budget that only just misses, add
  `--save_on_cpu` and confirm `PYTORCH_CUDA_ALLOC_CONF` carries
  `expandable_segments:True`.
- **`bf16 supported: False`.** Older cards quantize only; use
  `--load_in_4bit` and expect slower steps.
- **`flash_attention_2` fails.** The default `sdpa` needs nothing extra;
  only pass `--attn_impl flash_attention_2` after installing a matching build.
- **Chat template ignores the kwargs.** `render_chat` retries without them, so
  a template that rejects `enable_thinking` still renders.
- **Windows.** Activate with `.venv-gpu/Scripts/activate`; the scripts already
  look for `Scripts/python.exe`.

## License

MIT, see LICENSE.
