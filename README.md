# Panto Engine

The training engine of Laertes. The name is short for Pantognostis, Greek for "the one who knows all": the engine
keeps the record of every run and of every error a model made.

Version 0.1.0 (2026-11-25). The engine trains a small student with LoRA, lets a larger open teacher label the
training data, and measures every run on frozen test sets: correctness per subset, kinds of error, speed per call
and memory. The first task on the engine is Nostos v2 (tool calling, `../models/nostos/v2`).

## What the engine does

One loop with six stages, and two later stages that scan a trained student and edit it. Each stage reads files and writes files, so a loop can stop and go on at any stage.

| Stage | Command | Input | Output |
|---|---|---|---|
| 1 | `panto data TASK --split test\|train` | templates and slot lists of the task | frozen test sets once, training candidates |
| 2 | `panto filter TASK` | candidates, every test set | training file without duplicates and without test overlap, `filter_check.json` |
| 3 | `panto teach TASK --run ID` | training file | top 64 log probabilities of the teacher at every gold token, token agreement per kind |
| 4 | `panto train TASK --run ID --mode gold\|soft\|mix` | training file, teacher labels | LoRA adapter of the student |
| 5 | `panto eval TASK --run ID [--guard]` and `panto bench` | adapter, frozen test sets | one line per question, counts per subset, speed |
| 6 | `panto critique TASK --run ID --set S` | wrong answers of stage 5 | error report by kind of error and gold tool |
| 7 | `panto scan TASK --run ID [--samples 100]` | student with merged adapter, dev split | `scan.json`, `scan_protect.json`, `scan_report.md` |
| 8 | `panto edit TASK --run ID --scan ID --plan laser\|spectrum` | scan, dev split | new run with `edit.json`, then stage 5 on every frozen set |
| 8 | `panto edit TASK --run ID --plan rome\|memit\|steer\|arith` | training rows without dev and test ids, dev split | new run with `edit.json`, merged model, `deltas.pt` |
| 9 | `panto attribute TASK --run ID [--samples 2000]` | student with merged adapter, training rows without dev and test ids | `attribution.json`, `attribution.pt`, `attribution_report.md` |

`panto loop TASK --run ID` runs stages 3 to 6 in a row. `panto compare TASK A B --set S` tests two runs against each
other with the exact McNemar test per subset. `panto runs TASK` prints the table of all runs.
`panto probe TASK --run ID "request"` answers one request with its timing. `panto export TASK --run ID --out DIR`
writes the student with merged adapter as a plain model folder. `panto selftest` runs the unit tests.

## Scan and edit

`panto data TASK --split dev [--n 400]` draws 300 to 500 rows with a fixed seed from the training file of stage 2 and
writes `dev.jsonl`. The file is written once. Rows that repeat a test request or hold a test slot value are dropped
before the draw. Training excludes the rows with `panto train --exclude-dev`. A run trained without this flag has seen
the dev rows, and `edit.json` says so in `dev_seen_in_parent_training`. Scan and edit read the dev split and never a
frozen test set.

`panto scan` changes nothing. Per linear matrix it writes the SNR by the Marchenko-Pastur bound on the singular values
and the effective rank. One backward pass on the dev rows gives the gradient norm per block and, for each MLP matrix,
the gradient with respect to the top 16 singular values. Super weight candidates are the largest scalars in the
column of a `down_proj` whose input channel is more than 20 times the median on the dev rows. `scan_protect.json` lists
them, the embedding and the output layer. A matrix on that list is never edited.

`panto edit` writes a new run, `RUN-laser` or `RUN-spectrum` (`--new` sets the id).

- `laser`: no training. The top 12 MLP matrices of the gradient ranking, without protected ones, are tried at the
  rank fractions 0.9, 0.8, 0.6, 0.2, 0.1, 0.05 and 0.01 by truncated SVD. Each try is scored on dev with `call_ok`.
  The best try is applied if it gains at least 1 point. Up to 3 rounds. The result is a merged model folder under
  `~/.cache/laertes/panto/TASK/NEW/model`, which `eval`, `bench`, `probe` and `export` load like an adapter.
- `spectrum`: stage 4 again with LoRA only on the top 25 % of the linear matrices by SNR. Data, mode, seed,
  learning rate, anchor and selfgen targets come from `train.json` of the parent; `--train-batch-size` and
  `--train-token-budget` set the batch. `train.run(layers=...)` takes `{layer index: [module names]}`.

## Reading single weights and editing them directly

The decision point is the position right after `- tool:` in the thought, teacher forced on the gold target.
`m = logit(first token of the gold tool) - logit(" none")`. A row is `wrong_none` when the gold has a call and the
argmax there is ` none`.

`panto attribute` changes nothing. It sorts up to 2000 training rows (never dev or test ids) by the argmax at the
decision point, then measures each MLP neuron of each layer over the `wrong_none` rows: gradient times activation,
and attribution patching toward the mean of the `right_call` rows. Neuron c of layer l is `gate_proj` row c,
`up_proj` row c and `down_proj` column c. Exact checks patch the top 10, 40 and 160 neurons, and add the
per-layer steering vector as an `o_proj` bias; both count flipped `wrong_none` rows and broken `right_none` rows.
`--set S` reads a frozen test set for diagnosis only; that file is marked and no edit reads it.

The four direct plans of `panto edit` fit on training rows without dev and test ids and gate on dev with the
same 1 point rule as `laser`. Each scale is scored; the best one counts only with the gain.

- `rome`: rank 1 in one `down_proj`: mean key of the `wrong_none` rows, value from 25 Adam steps on the residual at
  the decision point, second moment of keys from every position of 64 fit rows. Scales 0.25, 0.5, 1, 2.
- `memit`: least squares in 3 `down_proj` layers, one value per `wrong_none` row; `right_none` and `right_call`
  rows enter as keys with value 0, so they keep their answer.
- `steer`: right_call mean minus wrong_none mean of the residual entering one layer, written into the `o_proj` bias of
  that layer. The saved config gets `attention_bias: true` with zero q/k/v biases, so plain transformers loads it.
- `arith`: base weights plus a sum of LoRA deltas, `--mix "r9-q3:0.5;r9-q3:1,r10-q3:0.5"` (each `;` one candidate).

`--layers` picks the layers; without it rome and memit take the layers with the largest attribution in
`attribution.json` of the parent, steer takes its best layer there or tries every layer on the fit rows.

## Live edits during training

`panto train` reads `runs/RUN/live_edits.jsonl` after every optimizer step and applies the lines that are due
(`at_step`), with one `os.stat` per step while the file is unchanged. `panto live TASK --run ID '{"op": ...}'`
checks a line and appends it. Ops: `delta` (a `deltas.pt` of `panto edit`), `rank1`, `zero` (rows or columns),
`scale`, `lora_scale` and `rollback`. Each outcome goes to `live_edits.log.jsonl`; a bad line is logged and skipped.
Base weights stay frozen for the optimizer; their changes are kept as float32 deltas and saved as `base_edits.pt`
next to the adapter, and `load_student` applies that file before the adapter. The KL anchor sees the edited base.

`panto train --auto-edit N` closes the loop without a person. Every N steps, 64 check rows and 64 control rows are
drawn from the training rows (never a dev or test id). Check rows whose argmax at `- tool:` misses the gold token
are the errors. Attribution patching on them gives the top `--auto-k` neurons (default 32). `--auto-plan`
(`rows`, `rome` or `steer`) builds the change, sized by a line search on the check rows. The change goes in
through the live edit hook. It stays when the check errors fall and the control accuracy falls by at most 1
point; otherwise the exact bits come back. Each try is a line in `runs/RUN/auto_edits.jsonl`, and a kept edit
has the id `auto-STEP`. `rows` takes one gradient step on the `down_proj` columns of the top neurons, and nothing
else moves.

Both plans print the `panto eval` and `panto compare` commands for the parent and the new run on every frozen set.
`edit.json` holds every tried and applied change and four abort checks. Any one of them rejects the edit.

| Check | Decided |
|---|---|
| `call_ok` falls by more than 1 point on any frozen set | after `panto eval --guard` and `panto compare` |
| `valid_json` falls by more than 0.5 points on any frozen set | after `panto eval --guard` |
| no gain of at least 1 point of `call_ok` on dev | by the edit itself |
| GPU time above 2 hours | by the edit itself |

An edit counts only when no frozen set is worse and dev is better. It comes from one run and one seed and says so.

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
