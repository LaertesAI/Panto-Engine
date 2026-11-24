# Panto Engine

The training engine of Laertes. The name is short for Pantognostis, Greek for "the one who knows all": the engine
keeps the record of every run and of every error a model made.

State on 2026-11-24: this repository holds the plan. No code is written yet. The first loop is taken from the first
training run of Nostos (tool calling) on Qwen2.5-0.5B.

## What the engine does

One loop with six stages. Each stage reads files and writes files, so a loop can stop and go on at any stage.

| Stage | Input | Output | Who works |
|---|---|---|---|
| 1. `data` | templates, slot lists, earlier error reports | candidate examples | scripts, later the teacher |
| 2. `filter` | candidates, every test set | examples without duplicates and without overlap with a test set | rules (the job of Klea) |
| 3. `teach` | examples | teacher answers with token probabilities, checked against the gold answer | a larger open model |
| 4. `train` | checked examples | an adapter for the student | LoRA on the student model |
| 5. `eval` | the adapter, the frozen test set | counts per measure, one line per test question | scoring script with gold answers |
| 6. `critique` | the wrong answers of stage 5 | an error report: kind of error, count, examples, proposed new templates | a larger model as critic |

Stage 6 feeds stage 1 of the next round. The test set stays the measure. The critic sorts errors and proposes
examples, it never scores a run.

## Rules

1. A test set is frozen before the first training and never enters stage 1 to 4.
2. Every proposal of the critic passes stage 2 and stage 3 before it reaches training.
3. Teacher and critic are models whose licence allows training on their output. Output of hosted models that forbid
   this in their terms is never used as training data.
4. Every run gets a folder with its settings, the hashes of its data, its measures and its duration.
5. A run on rented hardware or through a paid API waits for a yes and has a spending limit.
6. A result from one run and one seed says so.

## Planned commands

| Command | Stage |
|---|---|
| `panto data TASK` | 1 |
| `panto filter TASK` | 2 |
| `panto teach TASK --teacher MODEL` | 3 |
| `panto train TASK --student MODEL` | 4 |
| `panto eval TASK --run ID` | 5 |
| `panto critique TASK --run ID --critic MODEL` | 6 |
| `panto loop TASK --rounds N` | all six, N times |
| `panto runs` | list of runs with their measures |

## Models and hardware, in order

| Step | Student | Machine |
|---|---|---|
| 1 | Qwen2.5-0.5B | one PC with 6 GB of graphics memory |
| 2 | Qwen or another small model | a rented GPU server |
| 3 | a larger model | a larger server |

Licence: not chosen yet.
