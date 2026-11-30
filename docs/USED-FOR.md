# What the engine was used for

State: 2026-11-30. Numbers carry their source. One run and one seed unless stated. EUR do not appear here: the engine trains locally, and no run here cost money.

## Nostos, rounds 1 to 10 (tool calling)

Source: run folders `models/nostos/v2*` of the lab, summarised in the Recon report of `LaertesAI/nostos` (open PR 2 on 2026-11-30, so these rows are not on its `main` yet). Student in rounds 1 to 8: Qwen2.5-0.5B-Instruct, classic one-JSON format, LoRA rank 16, teacher Qwen2.5-1.5B in 4 bit. Round 9: native format, gold labels only.

| Round | Run | Examples | Steps | Train time | Note |
|---|---|---|---|---|---|
| 1 | think-mix | 4,915 | 1,022 | 3,492 s | main 71.8 % |
| 2 | r2-mix | none | none | none | failed, CUDA out of memory (other processes held the card) |
| 3 | r3-mix | 9,637 | 2,090 | 6,787 s | when2call 66.7 %, own BFCL subset fell to 29.6 % |
| 4 | r4-mix | 13,487 | 2,854 | 9,057 s | foreign schemas against the "no tool" bias, BFCL subset 41.3 % |
| 5 | r5-mix | 15,604 | 3,038 | 12,033 s | |
| 6 | r6-mix | 16,473 | 3,110 | 10,159 s | |
| 7 | r7-mix | 16,826 | 3,246 | 9,739 s | main 91.0 %, fresh_penelope4 83.9 % |
| 8 | r8-mix | 18,214 | 3,606 | 17,048 s | fresh_penelope4 90.4 % |
| 9 | r9-n | 21,856 | 4,620 | 17,831 s | Qwen2.5-0.5B, native format |
| 9 | r9-q3 | 21,856 | 4,610 | 24,447 s | Qwen3-0.6B (Apache 2.0), peak 2,542 MiB on a PC with 6 GB of graphics memory |
| 10 | r10-q3 | 24,058 | 8,633 planned | pending | training until about 03:00 on 2026-12-01, no result yet |

Round 9 results (r9-q3, scale 1 / scale 0.7), own sets: main 93.0 / 94.8, fresh_penelope4 93.5 / 95.2, fresh_penelope5 94.9 / 95.2, own BFCL 68.0 / 73.4, when2call 64.0 / 56.3, dev9 67.0 / 47.7. Official BFCL single turn, pooled, 13 files, n = 3,641 (A836): r9-q3 61.71 %, s07-b0 (scale 0.7) 67.45 %, untrained Qwen3-0.6B FC 71.00 %. Official overall (2026-11-30 00:10): untrained 21.24, s07-b0 19.72, r9-q3 17.94. The trained models stay below the untrained base on official BFCL. The three aggregations are not comparable with each other (F804). The sealed final test set was never measured.

The switches `PANTO_LORA_SCALE` (scale 0.7), `PANTO_CALL_BIAS`, `--anchor`, `selfgen` and `--targets` were added for rounds 9 and 10. Reason: r9-q3 lost 8 to 33 points against untrained Qwen3-0.6B in official BFCL categories (28.11.2026), and training on text the base already writes (selfgen) moves the weights less. Decode bias trades missing-argument refusals for calls one to one: dev9 at bias 0 to 4 reads 67.0, 56.7, 47.7, 42.0, 39.3 %, so round 10 changes the training (24,058 rows, anchor 0.3, learning rate 2e-4).

## Sleep cycle (Paper 79, in review as PR 1, 3, 4)

Paper 79 (30.11.2026): a theorem says dreams that come only from the model add no knowledge about the world. Toy experiment on CPU, byte model, Python source then software documentation, 2 seeds. Change in bits per byte on task A after phase B (A was 2.950 before phase B, B 3.816):

| Arm | Change on A |
|---|---|
| only new data | +0.277 (forgetting) |
| distillation on new data | -0.035 |
| dream, own text | -0.049 |
| dream with teacher logits | -0.062 |
| real old data (upper bound) | -0.311 |

The model learns the new material 0.15 to 0.19 bpb worse with dreams. The experiment does not say why dreams work. `panto sleep` (PR 1) implements a night cycle from 23:00 to 07:00: prepare (dreams, sampled practice rows, bank), train (LoRA on the night base, KL anchor), morning (gate on frozen sets, merge into the next base). The gate rejects the night when one set falls by more than `--max-drop` points (default 1.0). The Nostos Recon report says the model trains nightly since 2026-11-30, but no night result is reported in the register or papers (unverified).

## Self-learning with a verifier (Paper 80)

Toy experiment on CPU: two-digit addition, 4 rounds, 2 seeds, accuracy in % after round 0 to 4:

| Arm | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| no verifier, replacing | 28.1 | 22.0 | 18.1 | 16.2 | 13.5 |
| exact verifier | 28.1 | 34.2 | 43.4 | 56.0 | 70.5 |
| noisy verifier (90 % / 30 % pass) | 28.1 | | | | 31.0 (within the spread) |
| oracle (correct solutions) | | | | | 99.3 |

Conditions for a system that develops its own model: a hard verifier, a frozen test set it cannot change, real data in training. `panto goal` (PR 5) and the sealed sets (`eval --unseal`, at most `sealed_max_uses` reads, logged) follow from this.

## Training precision (Paper 77)

QAT of the weights of small byte models on 3 million bytes of Python source, CPU, bits per byte on a test set. At a fixed parameter count (1.82 million quantized weights), 16 and 8 bit are level within the spread of two seeds and 4 bit lies 0.8 % behind 8 bit. At a fixed weight memory of about 13 Mbit, 4 bit wins with 2.374 bpb (mean of two seeds) ahead of 8 bit (2.529) and 16 bit (2.738). 1.58 bit reaches 2.510 and 2 bit 2.551 (one seed). The engine itself was not used for this run (own small scripts), so this is context for the choice of precision on the server steps (unverified whether the lab used the engine here).

## Smaller facts

- Handover of GPU: `wait_free` makes two sessions on one PC train one after the other. Round 2 failed because it started while other processes held the card, and two start attempts of round 10 failed with out of memory.
- Open PR chain 1 to 5 is "in review". Nothing in it is claimed as measured beyond the papers above.
