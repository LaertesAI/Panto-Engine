<p align="center"><img src="docs/hero-panto.jpg" alt="Panto Engine — Day / Night Sleep Training & Open Weight Programming" width="100%"></p>

<p align="center">
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/v0.1.0-Apache_2.0-6FA58C?style=flat-square&labelColor=181818" alt="v0.1.0 Apache 2.0"></a>
  <a href="tests/"><img src="https://img.shields.io/badge/selftest-178_passing-6FA58C?style=flat-square&labelColor=181818" alt="178 tests passing"></a>
  <a href="panto/sleep.py"><img src="https://img.shields.io/badge/cycle-Day%2FNight_Sleep-D2693F?style=flat-square&labelColor=181818" alt="Day/Night Sleep"></a>
  <a href="panto/owp.py"><img src="https://img.shields.io/badge/weights-Open_Weight_Programming-D2693F?style=flat-square&labelColor=181818" alt="Open Weight Programming"></a>
</p>

# Panto Engine

**Day/Night sleep training, distillation, and transactional weight programming for small local language models.**

Panto (*Pantognostis*, Greek for "the one who knows all") is the open-source training engine of **Laertes**. It trains small local specialist models (0.5B–3B, starting with **Nostos 0.6B** for tool calling) on consumer GPUs, tracks every run and failure mode against frozen test sets, and consolidates memory in Day/Night cycles without catastrophic forgetting.

<p align="center"><img src="docs/panto-sleep-loop.jpg" alt="Day / Night Sleep Consolidation — Panto Engine + Nostos 0.6B" width="94%"></p>

## Why Panto Engine

| Capability | Module | What it does |
|---|---|---|
| **Day / Night Sleep Cycles** | [`panto/sleep.py`](panto/sleep.py), [`panto/goal.py`](panto/goal.py) | Day rounds train targeted LoRA updates against strict regression gates. Night cycles (`prepare` → `train` → `morning`) consolidate via replay dreams with a KL anchor and `k=4` verifier-checked self-practice sampling. |
| **Open Weight Programming (`panto owp`)** | [`panto/owp.py`](panto/owp.py) | Declarative, transactional direct weight edits (`rome`, `memit`, `steer`, `laser`, `scale`, `zero`) with pre/post metric verification, automatic bit-exact rollback on regression, and a JSONL audit ledger (`owp_ledger.jsonl`). |
| **Continual Surgery & Merging** | [`panto/surgery.py`](panto/surgery.py), [`panto/guardproj.py`](panto/guardproj.py), [`panto/rankprune.py`](panto/rankprune.py) | Spectral surgery, OPLoRA orthogonal protection, TIES-Merging / DARE, and per-module LoRA rank pruning to protect prior capabilities. |
| **Vocab Pruning & Distillation** | [`panto/distill.py`](panto/distill.py) | Prunes student embeddings and `lm_head` to domain tokens with soft-label remapping and temperature-scaled KL distillation. |
| **Looped Depth, Curriculum & Speculative Drafting** | [`panto/looped.py`](panto/looped.py), [`panto/curriculum.py`](panto/curriculum.py), [`panto/specdecode.py`](panto/specdecode.py) | Weight-tied `LoopedBand` with `AdaptiveLoopHalting`, entropy-bifurcated curriculum + reference-free SimPO abstention margin loss, and lossless rejection-sampling speculative verification. |
| **Chronos Failure Harvest** | [`panto/tasks/chronos.py`](panto/tasks/chronos.py) | Converts failed tool calls from the owner's own recorded [Penelope](https://github.com/LaertesAI/Penelope) sessions into offline-verified training rows (`source: "owner"` strictly enforced). |

## Quickstart

```bash
git clone https://github.com/LaertesAI/Panto-Engine.git
cd Panto-Engine
pip install -e .

# Run the offline CPU unit test suite (178 tests, ~5 seconds)
panto selftest
```

Typical training and consolidation workflow:

```bash
# 1. Build frozen test sets & filtered training data
panto data ../models/nostos/v2 --split test
panto data ../models/nostos/v2 --split train
panto filter ../models/nostos/v2

# 2. Run teacher labeling, LoRA training, evaluation & error critique
panto loop ../models/nostos/v2 --run r1 --mode mix

# 3. Run one Night Sleep consolidation cycle (replay dreams + k=4 practice + morning gate)
panto sleep ../models/nostos/v2 --tag night-1 --limit 800 --replay-limit 600

# 4. Run a transactional Open Weight Programming edit with automatic rollback
panto owp ../models/nostos/v2 --run r1 --program edit_plan.json

# 5. Inspect all runs
panto runs ../models/nostos/v2
```

> **Multi-session GPU safety:** Every GPU command waits until no other Python process holds >1 GiB on the card (30 s poll, 45 min timeout), preventing accidental OOM collisions on single-GPU machines.

## Pipeline Overview

Each stage reads and writes plain files under `TASK/runs/ID/` (adapters and teacher logits live under `~/.cache/laertes/panto/`), so any pipeline can stop and resume cleanly.

| Stage | Command | Purpose |
|---|---|---|
| **Data & Filter** | `panto data`, `panto filter` | Freeze test sets once; deduplicate and strip any test-set overlap (`filter_check.json`). |
| **Teach & Train** | `panto teach`, `panto train` | Cache top-64 teacher logprobs; train LoRA (`gold` / `soft` / `mix`) with optional KL anchor (`--anchor`) and live weight edits (`--auto-edit`). |
| **Evaluate & Critique** | `panto eval`, `panto bench`, `panto compare`, `panto critique` | Measure strict JSON `call_ok` with Wilson 95% CIs, exact McNemar tests, TTFT/decode latency, and categorized error reports. |
| **Sleep & Goal** | `panto sleep`, `panto goal` | Nightly replay-dream consolidation (`prepare` / `train` / `morning`) and autonomous day rounds toward `goal.json` targets. |
| **Scan, Attribute & Edit** | `panto scan`, `panto attribute`, `panto edit`, `panto owp`, `panto live` | Marchenko-Pastur SNR & super-weight protection, neuron attribution patching, and gated `laser` / `spectrum` / `rome` / `memit` / `steer` / `arith` edits. |

Full CLI flags and data schemas are documented in [`docs/COMMANDS.md`](docs/COMMANDS.md) and [`docs/FORMATS.md`](docs/FORMATS.md).

## Measured Results & Honesty

Every reported result names its run, model, dataset, hardware, and seed. Full tables live in [`docs/USED-FOR.md`](docs/USED-FOR.md).

- **Nostos 0.6B (`Qwen3-0.6B`, Apache 2.0):** Reaches **94.2–96.5%** on internal `main` tool-calling suites and **91.8%** on unseen `fresh_penelope5` tools (+56.4 pts over untrained base), running in `<2 GB` VRAM.
- **Open gap (tracked actively):** On official BFCL v4 single-turn, early rounds showed over-abstention (high irrelevance accuracy, lower relevance accuracy). Night sleep cycles (`panto sleep`) and SimPO abstention margin loss (`panto/curriculum.py`) are actively targeting this gap.
- **Toy validation runs (Papers 77, 79, 80):** Sleep replay prevented forgetting (`-0.049` bpb with own dreams vs `+0.277` bpb without replay); verifier-gated self-practice climbed from `28.1%` → `70.5%` in 4 rounds (while unverified self-training collapsed to `13.5%`).

<p align="center"><img src="docs/r9-q3-sets.png" alt="Nostos r9-q3 accuracy across frozen test sets at LoRA scale 1.0 and 0.7" width="84%"></p>

<details>
<summary><strong>Deep Technical Reference (Scan/Edit, Live Edits, Metrics, Chronos & Rules)</strong></summary>

### Direct Weight Editing & Live Edits
- **`panto scan`:** Computes Marchenko-Pastur SNR, effective rank, block gradient norms, and super-weight protection (`scan_protect.json`, embeddings and `lm_head` are never edited).
- **`panto attribute`:** Measures neuron-level gradient × activation and attribution patching at the `- tool:` decision point on training rows (never dev or test IDs).
- **`panto edit`:** Supports `laser` (truncated SVD search), `spectrum` (top-25% SNR LoRA), `rome` (rank-1 `down_proj`), `memit` (3-layer least-squares), `steer` (`o_proj` residual bias), and `arith` (LoRA delta arithmetic). Every edit requires ≥1 pt dev gain and zero regression on frozen sets.
- **`panto train --auto-edit N` / `panto live`:** Applies checked edits mid-training (`live_edits.jsonl`) with bit-exact rollback if control accuracy drops >1 pt.

### Core Metrics (`eval/SET/metrics.json` & `bench_*.json`)
- **Accuracy:** `call_ok` (strict typed JSON), `name_ok`, `valid_json`, `host_ok`, `call_ok_ci95` (Wilson interval), exact McNemar `panto compare`.
- **Error taxonomy:** `wrong_tool`, `said_none_but_tool_fits`, `called_but_none_fits`, `invented_tool`, `argument_missing`, `argument_extra`, `argument_value`, `words_around_json`, `invalid_json`.
- **Speed & cost:** `ttft_s`, `total_s` (mean/median/p90), `decode_tok_s`, `thought_tokens`, peak VRAM, GPU minutes (`jobs.jsonl`).

### Non-Negotiable Data & Eval Rules
1. Frozen test sets are created before training and never enter stages 1–4.
2. Sealed sets (`sealed_sets` in `task.json`) require explicit `panto eval --unseal NAME` and log every read.
3. Only open-licensed models whose terms allow training on outputs are used as teachers.
4. User data never enters Laertes model training; `panto chronos` rejects any checkpoint without `"source": "owner"`.
5. Single-run, single-seed results are explicitly labeled as such.

### Idle & Systemd Runners
- `scripts/dream_idle.sh start|stop`: Runs sleep steps when the workstation is idle (e.g. via `hypridle`), checkpointing cleanly with exit code `75` on user input.
- `scripts/night.sh` & `scripts/goal_runner.sh`: Systemd user units with `InaccessiblePaths` isolating frozen test sets during training.

</details>

## License

Open Source under the **Apache License 2.0** — free for personal, research, and **commercial** use. See [`LICENSE`](LICENSE).
