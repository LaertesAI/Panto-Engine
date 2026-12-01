# Panto-Engine Runners & Multi-Model Configs

Cross-platform (Linux, Windows, Google Colab) runners, configs for all **8 Laertes specialist models** (`mini`, `standard`, `pro`), and dataset builders for **Telemach (Coder)** and **Utis (Privacy/PII)**.

## 1. Two-Arm Parallel Runner on Colab L4 (24 GB)

Runs two experiment arms simultaneously on a single 24 GB L4 (~12 GB total VRAM, staggered start, automatic checkpointing & resume):

```bash
python runners/run_two_arms_l4.py /path/to/task_dir \
  --arm-a "r2-lr2e4:--lr 2e-4 --anchor 0.3 --seed 0" \
  --arm-b "r2-lr3e4:--lr 3e-4 --anchor 0.2 --seed 1"
```

## 2. All 8 Laertes Models (`mini` / `standard` / `pro`)

Pre-generated `task.json` and `goal.json` live under `runners/configs/<model>/<tier>/` for:
- `nostos` (Tool-Calling), `telemach` (Coder), `utis` (Privacy/PII), `aiolos` (Compression), `argos` (Judge), `klea` (Data Filter), `proteus` (ML Engineering), `tiresias` (Router).

Regenerate anytime:
```bash
python runners/generate_model_configs.py
```

## 3. Build Coder (`Telemach`) & Privacy (`Utis`) Datasets

```bash
# Telemach (Coder): local workspace JSONL + open-license HF datasets (CommitPackFT + CodeFeedback)
python runners/build_coder_dataset.py --out runners/configs/telemach/mini/data --local-root "/path/to/workspace" --hf

# Utis (Privacy/PII): synthetic DE + developer secrets + ai4privacy/pii-masking-400k (DE/EN)
python runners/build_privacy_dataset.py --out runners/configs/utis/mini/data --hf
```
