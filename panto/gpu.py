"""GPU helpers: wait for a free card, time a job, log its seconds and peak memory."""
import json
import os
import subprocess
import time

import torch

from .io import now


def vram_gb():
    """Total VRAM of GPU 0 in GiB, or 0.0 when no CUDA device is available."""
    if not torch.cuda.is_available():
        return 0.0
    try:
        return round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    except Exception:
        return 0.0


def wait_free(max_minutes=45, limit_mib=1024, poll_s=30):
    """Waits until no other python process holds more than limit_mib on the GPU (Linux) or until sufficient VRAM is
    free (Windows / Colab containers without /proc). Returns the minutes waited."""
    me = os.getpid()
    has_proc = os.path.isdir("/proc")
    t0 = time.time()
    while True:
        busy = []
        try:
            out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=10).stdout
        except Exception:
            return 0.0
        for line in out.strip().splitlines():
            parts = [x.strip() for x in line.split(",")[:2]]
            if len(parts) < 2:
                continue
            pid, mem = parts
            if not pid.isdigit() or int(pid) == me:
                continue
            used = int("".join(c for c in mem if c.isdigit()) or 0)
            if used <= limit_mib:
                continue
            if has_proc:
                try:
                    comm = open(f"/proc/{pid}/comm").read().strip()
                except OSError:
                    continue
                if comm.startswith("python"):
                    busy.append(int(pid))
            else:
                # Windows / isolated container: treat any other compute app above limit_mib as busy.
                busy.append(int(pid))
        if not busy:
            return round((time.time() - t0) / 60, 1)
        if time.time() - t0 > max_minutes * 60:
            raise SystemExit(f"GPU still held by processes {busy} after {max_minutes} min")
        print(f"GPU held by {busy}, waiting", flush=True)
        time.sleep(poll_s)


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Timer:
    def __enter__(self):
        sync()
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        sync()
        self.s = time.perf_counter() - self.t


def peak_mib():
    return round(torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else 0


def log_job(run_dir, job, seconds, **extra):
    """One line per job in <run>/jobs.jsonl. The sum of seconds is the GPU time of the run."""
    row = dict(job=job, seconds=round(seconds, 1), peak_mib=peak_mib(), time=now(), **extra)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "jobs.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    print("JOB", json.dumps(row), flush=True)
