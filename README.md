# Panto Engine

The training engine of Laertes. The name is short for Pantognostis, Greek for "the one who knows all": the engine
keeps the record of every run and of every error a model made.

Version 0.1.0 (2026-11-25). The engine trains a small student with LoRA, lets a larger open teacher label the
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

`panto loop TASK --run ID` runs stages 3 to 6 in a row. `panto compare TASK A B --set S` tests two runs against each
other with the exact McNemar test per subset. `panto runs TASK` prints the table of all runs.
`panto probe TASK --run ID "request"` answers one request with its timing. `panto export TASK --run ID --out DIR`
writes the student with merged adapter as a plain model folder. `panto selftest` runs the unit tests.

Every GPU command first waits until no other Python process holds more than 1 GiB on the card, so two sessions on
one PC never train at the same time.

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

## Sleep cycle

`panto sleep TASK --tag NAME` runs one night in three steps (Papers 79 and 80 of LaertesAI/research):

- `prepare`: the night base writes dreams on replay rows and samples k answers per practice row. The task scorer checks each answer, and passes go into a bank that only grows.
- `train`: LoRA on the night base. Dream rows train through the KL anchor alone, which pulls toward the last released model.
- `morning`: gate on the frozen test sets. A released adapter is merged into the next night base.

Idle mode: `scripts/dream_idle.sh start|stop` lets the cycle run while the PC is on and nobody uses it. hypridle calls `start` after 20 minutes without input and `stop` on the next input. Each step then finishes its batch, saves (generation per batch, training with LoRA and optimizer state, morning per test set) and exits with code 75. The next idle period continues at the same place. Settings live in `~/.config/laertes/dream.env`; without that file nothing starts.

`scripts/night.sh TASK NIGHTS [options]` runs each step in its own systemd user unit behind the GPU lock. The train unit has `InaccessiblePaths` on every test set file, so it cannot read them.

## Goal mode

`panto goal TASK` works toward the target scores in `goal.json` without a human. Each day round trains LoRA on the champion, the current base of the sleep cycle, with one configuration on the next slice of the data. The round is then scored on the target and guard sets. A round that lowers the shortfall without letting any set fall more than 1 point is merged into a new champion, which the nights share. The next configuration changes one knob of the best configuration so far. When the shortfall reaches 0, the sealed set is read once, and the rounds stop.

`scripts/goal_runner.sh` (service `laertes-goal`) runs the steps in the day. It waits during the night window, while rounds started by hand run, and while day dreams run. `panto goal TASK --step status` prints the report and writes `runs/goal/status.md`.

Sealed sets (`task.json` "sealed_sets") can be read only through `panto eval --unseal NAME`. Every read is logged, and after `sealed_max_uses` reads (default 3) the command needs `--force`. Loops get InaccessiblePaths on them.

## Models and hardware, in order

| Step | Student | Machine |
|---|---|---|
| 1 | Qwen2.5-0.5B | one PC with 6 GB of graphics memory |
| 2 | Qwen or another small model | a rented GPU server |
| 3 | a larger model | a larger server |

Licence: not chosen yet.
