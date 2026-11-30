# Stages, task kinds and file formats

State: 2026-11-30, `engine-0.1`.

## The six stages

| Stage | Command | Reads | Writes |
|---|---|---|---|
| 1 data | `panto data` | templates and slot lists of the task (`build(split)`) | `data/<test file>.jsonl` once, `data/frozen.json` (hash per test set), `data/<candidates_file>` (default `candidates.jsonl`) |
| 2 filter | `panto filter` | candidates, every test set | `data/<train_file>`, `data/filter_check.json` (checks plus `dropped`) |
| 3 teach | `panto teach` | train file | `~/.cache/laertes/panto/TASK/ID/teacher_soft.pt` = `{id: {ids, topk_idx, topk_logp, agree}}`, `runs/ID/teach.json` (agreement per kind, rows where the teacher disagrees most) |
| 4 train | `panto train` | train file, soft labels | `cache/ID/adapter`, `runs/ID/train.json` (time, throughput, loss curve, peak memory, `think`) |
| 5 eval | `panto eval`, `panto bench` | adapter, test sets | `runs/ID/eval/SET/pred.jsonl` and `metrics.json`, `bench_DEVICE.json`, `jobs.jsonl` |
| 6 critique | `panto critique` | wrong answers of stage 5 | `runs/ID/critique_SET.md` |

Rules of the engine: a test set is frozen before the first training and never enters stage 1 to 4. Every proposal of the critic passes stage 2 and 3 before it reaches training. Teacher and critic are models whose licence allows training on their output.

## task.json

| Key | Meaning |
|---|---|
| `name` | short name, also the cache folder name |
| `module`, `class` | Python file next to `task.json` and its class (subclass of a task kind) |
| `student`, `teacher` | Hugging Face ids; `teacher_4bit` (default true) |
| `data`, `runs`, `cache` | folders; defaults `data`, `runs`, `~/.cache/laertes/panto/NAME` |
| `test_sets` | `{name: file in data}` |
| `train_file`, `candidates_file` | checked training file; candidates (default `candidates.jsonl`) |
| `format` | `qwen3_native` for the native Qwen3 format; absent means the classic one-JSON format |

## Task kind: tool calling (`panto.tasks.toolcall.ToolCallTask`)

The only kind in 0.1. A subclass sets `self.catalog` and implements `build(split)`. The kind holds prompt, target, parsing, scoring, name guard and subsets.

Row fields: `id`, `host` (`penelope`, `claude-code`, `none`), `plugins` (list), `tools` (names in the catalog), `request`, `gold` (`{"name": ..., "arguments": {...}}` or `{"name": null}`), `kind` (`call`, `null`, `no_memory`, `missing_info`, `plugins`), plus free fields for subsets (`lang`, `held_out`, `tool`, `source`). Memory tools (`memory_go`, `memory_note`, `memory_map`) exist only on host `penelope`.

Output formats:

- Classic: up to 3 thought bullets in `<think>`, then one JSON object. The name guard restricts the tool name to the listed tools while decoding.
- Native (`qwen3_native`): Qwen3 chat template with `tools=[...]`, thought bullets, then one `<tool_call>` block per call, or one line `none: <reason>` without a block. No guard. Calls match order free.

Error categories: `right`, `wrong_tool`, `said_none_but_tool_fits`, `called_but_none_fits`, `invented_tool`, `argument_missing`, `argument_extra`, `argument_value`, `words_around_json`, `invalid_json`. Intervals: Wilson 95 %. Pair test: exact McNemar.

## Run folder

`TASK/runs/ID/`: `settings.json`, `train.json`, `teach.json`, `eval/SET/{pred.jsonl,metrics.json}`, `bench_*.json`, `critique_*.md`, `compare_*.json`, `jobs.jsonl`. `jobs.jsonl` has one line per job: `job`, `seconds`, `peak_mib`, `time` plus extras. The sum of `seconds` is the GPU time of the run. Adapters and labels are large and stay in the cache folder.

## Tests

`panto selftest` runs 21 unit tests in `tests/test_engine.py`: target format (with and without thought, no memory), user text, scoring (right, key order free, type matters, words around JSON), error categories, aggregate, `finished`, McNemar, Wilson, the filter, name guard (free inside thought, name forced, arguments free), call bias rules, order-free call matching, KL anchor (zero at init, scale), LoRA scale halves the update. All 21 passed on 2026-11-30, CPU, about 17 s.
