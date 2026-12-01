#!/usr/bin/env python3
"""Generate Panto task.json and goal.json configs for all 8 Laertes models across mini, standard, and pro tiers."""
import argparse
import json
import os


def build_configs(registry_path, out_root, only_model=None, only_tier=None):
    reg = json.load(open(registry_path, encoding="utf-8"))["models"]
    written = []
    for name, info in reg.items():
        if only_model and name != only_model:
            continue
        for tier, cfg in info["tiers"].items():
            if only_tier and tier != only_tier:
                continue
            target_dir = os.path.join(out_root, name, tier)
            os.makedirs(target_dir, exist_ok=True)
            task_json = {
                "name": f"{name}-{tier}",
                "role": info["role"],
                "module": info["module"],
                "class": info["class"],
                "student": cfg["student"],
                "teacher": cfg["teacher"],
                "teacher_4bit": True,
                "data": "data",
                "runs": "runs",
                "cache": f"~/.cache/laertes/panto/{name}-{tier}",
                "train_file": "train.jsonl",
                "test_sets": {"main": "test_main.jsonl"},
                "sealed_sets": {"final": "sealed_final.jsonl"},
                "sealed_max_uses": 3,
                "datasets": info["datasets"],
                "format": "qwen3_native",
            }
            if name == "utis":
                task_json["test_sets"] = {"de": "test_de.jsonl", "code": "test_code.jsonl"}
            goal_json = {
                "cycle": "dream",
                "slices": 4,
                "targets": {k: 90.0 for k in task_json["test_sets"]},
                "beat": {"model": cfg["student"], "margin": 15.0},
                "base_config": {
                    "--lr": cfg["lr"],
                    "--anchor": "0.3",
                    "--batch-size": str(cfg["batch_size"]),
                    "--token-budget": str(cfg["token_budget"]),
                },
            }
            with open(os.path.join(target_dir, "task.json"), "w", encoding="utf-8") as f:
                json.dump(task_json, f, indent=2)
            with open(os.path.join(target_dir, "goal.json"), "w", encoding="utf-8") as f:
                json.dump(goal_json, f, indent=2)
            written.append(target_dir)
    return written


def main(argv=None):
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="Generate Panto task.json + goal.json for all 8 Laertes models.")
    ap.add_argument("--registry", default=os.path.join(here, "models_registry.json"))
    ap.add_argument("--out", default=os.path.join(here, "configs"))
    ap.add_argument("--model", default=None, help="Single model name (e.g. telemach, utis)")
    ap.add_argument("--tier", default=None, choices=["mini", "standard", "pro"])
    args = ap.parse_args(argv)
    written = build_configs(args.registry, args.out, args.model, args.tier)
    print(f"Generated {len(written)} Panto model configs under {args.out}")


if __name__ == "__main__":
    main()
