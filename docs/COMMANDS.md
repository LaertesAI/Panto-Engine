# Commands and flags

State: 2026-11-30, `engine-0.1` as merged in PR 6 (`panto/cli.py`, 329 lines). Every command except `selftest` takes the task folder (or its `task.json`) as first argument. Every GPU command first calls `wait_free()`: it polls `nvidia-smi` every 30 s and waits up to 45 min until no other Python process holds more than 1024 MiB on the card, then continues or exits. Each command appends its command line with time to `runs/ID/settings.json`. The run id `base` is the student without adapter. On start the CLI sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` unless they are set, and prints `done in N s` (except for `runs` and `compare`).

## Commands

| Command | What it does | Flags (default) |
|---|---|---|
| `panto data TASK` | stage 1: `--split test` writes each frozen test set once (hash into `data/frozen.json`); `--split train` writes the training candidates | `--split test\|train` (required), `--seed` (1), `--force` (needs `--only`), `--only NAMES` (comma separated) |
| `panto filter TASK` | stage 2: removes duplicates and rows that overlap any test set, writes the `train_file` and `data/filter_check.json` with the dropped counts | none |
| `panto selfgen TASK` | the untrained student writes targets for rows it already answers right (native format only) | `--think/--no-think`, `--limit` (0), `--out` (`selfgen.jsonl`), `--sources` (all), `--batch-size` (8), `--token-budget` (6000) |
| `panto teach TASK --run ID` | stage 3: top 64 log probabilities of the teacher at every gold token and token agreement per kind; writes `teacher_soft.pt` into the cache and `teach.json` | `--run`, `--think/--no-think`, `--limit`, `--batch-size` (8), `--token-budget` (12000) |
| `panto train TASK --run ID` | stage 4: LoRA on the student | see training flags below, plus `--soft-from RUN` (use the labels of another run), `--probe N` (0) |
| `panto eval TASK --run ID` | stage 5: every test set, counts per subset, one line per question | `--guard` (name guard on), `--sets A,B`, `--limit`, `--batch-size` (16), `--token-budget` (16000; Qwen3-0.6B needs about 4000 with 2.4 GB free) |
| `panto bench TASK --run ID` | speed with one request at a time, writes `bench_DEVICE.json` | `--device cuda\|cpu` (cuda), `--n` (40), `--no-guard` |
| `panto compare TASK A B --set S` | exact McNemar test per subset, prints a table, writes `compare_B_S.json` into run A | `--set` (required) |
| `panto critique TASK --run ID --set S` | stage 6: error report by kind of error and gold tool | `--set` (required) |
| `panto loop TASK --run ID` | stages 3 to 6: teach (when the mode needs labels and none exist), train, eval without and with guard, bench, critique of every set | training flags below |
| `panto probe TASK --run ID "request"` | one request with its timing and load time | `--host` (`claude-code`), `--tools A,B`, `--device`, `--think/--no-think` |
| `panto chronos --task TASK --n N` | counterfactual calls for the owner's failed calls (checkpoints from `penelope replay checkpoints --owner`), checked offline by `penelope replay verify`, verified ones appended to `candidates.jsonl` (source `owner`, origin `chronos`; the alternative uses the same tool as the failed call) | `--n` (4), `--run` (`base`), `--temperature` (0.8), `--seed` (0), `--device`, `--penelope-bin` (`PENELOPE_BIN`, then the PATH), `--penelope-root`, `--think/--no-think` |
| `panto export TASK --run ID --out DIR` | student with merged adapter as a plain model folder plus `nostos_meta.json` | `--out` (required) |
| `panto runs TASK` | table of all runs | none |
| `panto selftest` | the 21 unit tests (`tests/test_engine.py`), exit code 0 when all pass | none |

`--think` is read from the run's `train.json` when not given; `--no-think` trains and decodes without the thought bullets.

## Training flags (`train` and `loop`)

| Flag | Default | Meaning |
|---|---|---|
| `--mode gold\|soft\|mix` | `mix` | gold labels only, teacher labels only, or both. `soft` and `mix` need `teacher_soft.pt` (run `teach` first) |
| `--epochs` | 1 | |
| `--lr` | 3e-4 | |
| `--seed` | 0 | |
| `--weight` | 0.5 | weight of the teacher term in `mix` |
| `--rank` | 16 | LoRA rank |
| `--batch-size` | 12 | |
| `--token-budget` | 7000 | |
| `--eval-batch` | 16 | batch size of the evaluation inside `loop` |
| `--anchor W` | 0.0 | weight of KL(base \|\| student) at the target tokens, adapter switched off for the base side, chunks of 48 positions; 0 is off |
| `--anchor-sources S` | all | sources that get the anchor |
| `--targets FILE` | none | jsonl in `data/` that replaces the targets (output of `selfgen`) |
| `--data FILE` | `train_file` | training jsonl in `data/`, one file per arm |

## Environment switches

| Variable | Effect | Read in |
|---|---|---|
| `PANTO_STUDENT` | replaces `student` of `task.json` | `panto/task.py` |
| `PANTO_TEACHER` | replaces `teacher` | `panto/task.py` |
| `PANTO_TEACHER_4BIT` | `0` or `1`: teacher in 4 bit NF4 or not | `panto/task.py` |
| `PANTO_STUDENT_4BIT` | `1`: student in 4 bit (only on cuda and without adapter) | `panto/models.py` |
| `PANTO_LORA_SCALE` | scales the LoRA update before merging, 0 is the base model, 1 the adapter (default 1) | `panto/models.py` |
| `PANTO_CALL_BIAS` | decode time: raises `<tool_call>` and lowers ` none` after `- tool:` (native format only), default 0 | `panto/generate.py` |

## Open pull requests: further commands

Not in `main`, listed from the branches, status "in review" (not run by anyone but the lab):

| PR | Branch | Adds |
|---|---|---|
| 1 | `feat/sleep` | `panto sleep TASK --step init\|prepare\|train\|morning\|all\|status\|pending` with `--tag`, `--base`, `--night`, `--practice`, `--replay`, `--k` (4), `--temperature` (0.8), `--real-frac` (0.3), `--dream-frac` (0.25), `--anchor` (0.3), `--lr` (2e-4), `--max-drop` (1.0), `--min-gain` (0.0) |
| 2 | `feat/weight-edit` | weight attribution, direct edit plans, live edits during training |
| 3 | `feat/layers` | `train --layers`, `--unfreeze`, `--decision-weight` |
| 4 | `feat/idle` | `sleep` idle mode |
| 5 | `feat/goal` | `panto goal TASK --step status\|pending\|next\|...`, sealed sets (`eval --unseal NAME`, `--force`) |

The defaults of the sleep flags come from the argument parser on `feat/goal` on 2026-11-30 and may change in review.
