# Panto Engine

The training engine of Laertes. The name is short for Pantognostis, Greek for "the one who knows all": the engine
keeps the record of every run and of every error a model made.

Version 0.1.0 (`pyproject.toml`, 2026-11-25), state of 2026-11-30 (`main` after PR 6, engine code of branch `engine-0.1`, last commit `0ceeb4e`). The engine trains a small student with LoRA, lets a larger open teacher label the
training data, and measures every run on frozen test sets: correctness per subset, kinds of error, speed per call
and memory. The first task on the engine is Nostos v2 (tool calling, `../models/nostos/v2`).

## What the engine does

One loop with six stages. Each stage reads files and writes files, so a loop can stop and go on at any stage.

| Stage | Command | Input | Output |
|---|---|---|---|
| 1 | `panto data TASK --split test\|train` | templates and slot lists of the task | frozen test sets once, training candidates |
| 2 | `panto filter TASK` | candidates, every test set | training file without duplicates and without test overlap, `filter_check.json` |
| 3 | `panto teach TASK --run ID` | training file | top 64 log probabilities of the teacher at every gold token, token agreement per kind |
| 4 | `panto train TASK --run ID --mode gold\|soft\|mix` | training file, teacher labels | LoRA adapter of the student |
| 5 | `panto eval TASK --run ID [--guard]` and `panto bench` | adapter, frozen test sets | one line per question, counts per subset, speed |
| 6 | `panto critique TASK --run ID --set S` | wrong answers of stage 5 | error report by kind of error and gold tool |

14 commands in total: `data`, `filter`, `selfgen`, `teach`, `train`, `eval`, `bench`, `compare`, `critique`, `loop`, `probe`, `export`, `runs`, plus `selftest`. Every flag with its default is in [`docs/COMMANDS.md`](docs/COMMANDS.md). Formats of task, rows and run folder are in [`docs/FORMATS.md`](docs/FORMATS.md). What the engine was used for, with results, is in [`docs/USED-FOR.md`](docs/USED-FOR.md).

`panto loop TASK --run ID` runs stages 3 to 6 in a row. `panto compare` runs the exact McNemar test per subset. `panto selfgen` lets the untrained student write training targets for rows it already answers correctly (native format only). `panto export` writes the student with merged adapter as a plain model folder.

Every GPU command first waits until no other Python process holds more than 1 GiB on the card (poll 30 s, gives up after 45 min), so two sessions on one PC never train at the same time.

### Switches added for rounds 9 and 10

| Switch | Effect |
|---|---|
| `PANTO_LORA_SCALE` | scales the LoRA update before merging: 0 is the base model, 1 the trained adapter |
| `PANTO_CALL_BIAS` | at decode time, raises `<tool_call>` and lowers ` none` after `- tool:` (native format only) |
| `PANTO_STUDENT`, `PANTO_TEACHER`, `PANTO_TEACHER_4BIT`, `PANTO_STUDENT_4BIT` | override models without editing `task.json` |
| `panto train --anchor W` | adds KL(base \|\| student) with the adapter switched off, in chunks of 48 positions |
| `panto train --targets F`, `--data F`, `--anchor-sources S` | selfgen targets, one training file per arm, anchor only on some sources |

## What it measures

| Measure | Where | Meaning |
|---|---|---|
| `call_ok` | `eval/SET/metrics.json` | the whole answer equals the gold answer, strict JSON, types included (true is not 1) |
| `name_ok` | same | the tool name equals the gold name |
| `valid_json` | same | the part after the thought is exactly one JSON object |
| `host_ok` | same | the thought names the right host and whether it has memory |
| `call_ok_ci95` | same | Wilson interval of `call_ok` |
| subsets | same | all, call, none_fits, no_memory, plugins, held_out, per host, per language |
| categories | same | right, wrong_tool, said_none_but_tool_fits, called_but_none_fits, invented_tool, argument_missing, argument_extra, argument_value, words_around_json, invalid_json |
| batched speed | same | seconds for the whole set, requests per second, mean new tokens, peak memory |
| `ttft_s` | `bench_DEVICE.json` | one request alone: prefill plus the first token |
| `total_s` | same | one request alone: until the call is complete (mean, median, 90th percentile) |
| `decode_tok_s` | same | new tokens per second after the first |
| `thought_tokens` | same | tokens of the thought, the price of thinking |
| `train_seconds`, `tokens_per_s` | `train.json` | training time, throughput, loss curve, peak memory |
| `token_agreement` | `teach.json` | share of gold tokens that are the teacher's first choice, per kind |
| GPU minutes | `jobs.jsonl` | one line per job |

## Run folder

`TASK/runs/ID/` holds `settings.json` (every command line with time), `train.json`, `teach.json`, `eval/SET/pred.jsonl`
and `metrics.json`, `bench_*.json`, `critique_*.md`, `compare_*.json` and `jobs.jsonl`. Adapters and teacher labels
are large and lie under `~/.cache/laertes/panto/TASK/ID/`. The run id `base` is the student without adapter.

## A task

Task kinds in 0.1: one, tool calling (`panto.tasks.toolcall.ToolCallTask`), with two output formats: the classic
one-JSON format and the native Qwen3 `<tool_call>` format (`"format": "qwen3_native"`). Row kinds are call, null,
no_memory, missing_info and plugins.

A task is a folder with `task.json` and a Python module. `task.json` names the module, the class, the student, the
teacher, the data folder, the test sets and the training file. The class extends a task kind of the engine
(today `panto.tasks.toolcall.ToolCallTask`) and implements `build(split)`. The kind holds prompt, target, parsing,
scoring, guard and subsets.

## Rules

1. A test set is frozen before the first training and never enters stage 1 to 4.
2. Every proposal of the critic passes stage 2 and stage 3 before it reaches training.
3. Teacher and critic are models whose licence allows training on their output. Output of hosted models that forbid
   this in their terms is never used as training data.
4. Every run gets a folder with its settings, the hashes of its data, its measures and its duration.
5. A run on rented hardware or through a paid API waits for a yes and has a spending limit.
6. A result from one run and one seed says so.

## Tests

`panto selftest` runs 21 unit tests (`tests/test_engine.py`, list in [`docs/FORMATS.md`](docs/FORMATS.md)): targets, scoring, error categories, McNemar and Wilson
tests, the filter, call bias, order-free call matching, the KL anchor and the LoRA scale. All 21 pass on 2026-11-30.
They run on the CPU in about 17 s.

## Used for

Details and tables in [`docs/USED-FOR.md`](docs/USED-FOR.md).

- Nostos rounds 1 to 10 (`LaertesAI/nostos`). Round 9 gave r9-q3, a LoRA on Qwen3-0.6B (Apache 2.0), trained on a PC with 6 GB of graphics memory (peak 2,542 MiB). It reaches 93.0 % on its main set and 61.71 % on the official BFCL single-turn pool (2026-11-28), under the untrained base at 71.00 %. Round 2 failed with out of memory. Round 10 (r10-q3, 24,058 rows) trains until about 03:00 on 2026-12-01 and is pending.
- Sleep cycle (Paper 79, toy runs on the CPU, 2 seeds): loss on old material +0.277 bpb without replay, -0.049 with own dreams, -0.062 with teacher logits, -0.311 with real old data.
- Self-learning with a verifier (Paper 80, toy runs): accuracy 28.1 to 70.5 % in four rounds with an exact verifier, 28.1 to 13.5 % when the data are replaced and no verifier checks them.
- Training precision (Paper 77, toy runs): at a fixed weight memory of about 13 Mbit, 4 bit reaches 2.374 bpb, 8 bit 2.529, 16 bit 2.738.
- The nightly sleep cycle from 23:00 to 07:00 and the day runner `panto goal` are in the open pull requests below, not in `engine-0.1`.

![Nostos r9-q3 on its own test sets at LoRA scale 1 and 0.7](docs/r9-q3-sets.png)

Call right in % on the frozen sets of Nostos v2. Scale 0.7 raises own BFCL from 68.0 to 73.4 and costs 19.3 points on
dev9 and 7.7 points on when2call. One run, one seed, no confidence intervals.

## In review

Open pull requests, chained. PRs 1 and 2 go onto `engine-0.1`, PRs 3 to 5 each onto the branch before.

| PR | Branch | Base | Title |
|---|---|---|---|
| 1 | `feat/sleep` | `engine-0.1` | panto sleep: nightly sleep cycle |
| 2 | `feat/weight-edit` | `engine-0.1` | Weight attribution, direct edit plans and live edits during training |
| 3 | `feat/layers` | `feat/sleep` | train: layer selection, gradual unfreezing, decision weight |
| 4 | `feat/idle` | `feat/layers` | panto sleep idle mode: dream while the PC is idle |
| 5 | `feat/goal` | `feat/idle` | panto goal: autonomous day rounds and sealed sets |

## Use

```bash
pip install -e .            # or: python -m panto.cli ...
panto selftest
panto data ../models/nostos/v2 --split test
panto data ../models/nostos/v2 --split train
panto filter ../models/nostos/v2
panto loop ../models/nostos/v2 --run think-mix --mode mix
panto runs ../models/nostos/v2
```

## Models and hardware, in order

| Step | Student | Machine |
|---|---|---|
| 1 | Qwen2.5-0.5B | one PC with 6 GB of graphics memory |
| 2 | Qwen or another small model | a rented GPU server |
| 3 | a larger model | a larger server |

Licence: not chosen yet.
