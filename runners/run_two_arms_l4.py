#!/usr/bin/env python3
"""Run two Panto training arms in parallel on a single 24 GB GPU (e.g. Colab L4).

Usage:
    python runners/run_two_arms_l4.py /path/to/task_dir \\
        --arm-a "r2-lr2e4:--lr 2e-4 --anchor 0.3 --seed 0" \\
        --arm-b "r2-lr3e4:--lr 3e-4 --anchor 0.2 --seed 1"
"""
import argparse
import os
import shlex
import subprocess
import sys
import time


def launch_arm(engine_dir, task_dir, run_id, extra_args, log_dir, batch_size, token_budget, ckpt_every):
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"{run_id}.log")
    cmd = [
        sys.executable, "-m", "panto.cli", "train", task_dir,
        "--run", run_id,
        "--batch-size", str(batch_size),
        "--token-budget", str(token_budget),
        "--checkpoint-every", str(ckpt_every),
        "--resume",
    ] + shlex.split(extra_args)
    env = os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    # Keep gradient checkpointing ON when sharing one 24 GB GPU across two concurrent arms (~12 GB total VRAM).
    env.setdefault("PANTO_GRAD_CKPT", "1")
    f = open(log_path, "w", encoding="utf-8")
    print(f"[LAUNCH {run_id}] {' '.join(cmd)} -> {log_path}", flush=True)
    proc = subprocess.Popen(cmd, cwd=engine_dir, env=env, stdout=f, stderr=subprocess.STDOUT)
    return proc, f, log_path


def parse_arm(spec):
    if ":" not in spec:
        raise ValueError(f"Arm spec must be 'RUN_ID:ARGS', got: {spec!r}")
    run_id, args = spec.split(":", 1)
    return run_id.strip(), args.strip()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run two Panto training arms concurrently on one 24 GB L4 GPU.")
    ap.add_argument("task_dir", help="Path to Panto task directory containing task.json")
    ap.add_argument("--engine-dir", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--arm-a", required=True, help="First arm as 'RUN_ID:--lr 2e-4 --anchor 0.3 --seed 0'")
    ap.add_argument("--arm-b", required=True, help="Second arm as 'RUN_ID:--lr 3e-4 --anchor 0.2 --seed 1'")
    ap.add_argument("--batch-size", type=int, default=16, help="Per-arm batch size (default 16 -> ~6 GB/arm)")
    ap.add_argument("--token-budget", type=int, default=16000, help="Per-arm token budget")
    ap.add_argument("--checkpoint-every", type=int, default=50, help="Checkpoint interval in steps")
    ap.add_argument("--log-dir", default="", help="Directory for arm logs (default: <task_dir>/runs/two_arms)")
    args = ap.parse_args(argv)

    id_a, flags_a = parse_arm(args.arm_a)
    id_b, flags_b = parse_arm(args.arm_b)
    log_dir = args.log_dir or os.path.join(args.task_dir, "runs", "two_arms")

    t0 = time.time()
    pa, fa, la = launch_arm(args.engine_dir, args.task_dir, id_a, flags_a, log_dir, args.batch_size, args.token_budget, args.checkpoint_every)
    time.sleep(5)
    pb, fb, lb = launch_arm(args.engine_dir, args.task_dir, id_b, flags_b, log_dir, args.batch_size, args.token_budget, args.checkpoint_every)

    try:
        rc_a = pa.wait()
        rc_b = pb.wait()
    finally:
        fa.close()
        fb.close()

    elapsed = time.time() - t0
    print(f"\n=== 2-Arm Run Complete ({elapsed / 60:.1f} min) ===", flush=True)
    print(f"  Arm A ({id_a}): rc={rc_a} | log={la}", flush=True)
    print(f"  Arm B ({id_b}): rc={rc_b} | log={lb}", flush=True)
    sys.exit(0 if (rc_a == 0 and rc_b == 0) else 1)


if __name__ == "__main__":
    main()
