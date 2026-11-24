"""GPU helpers: wait for a free card, time a job, log its seconds and peak memory."""
import json
import os
import subprocess
import time

import torch

from .io import now


def wait_free(max_minutes=45, limit_mib=1024, poll_s=30):
    """Waits until no other python process holds more than limit_mib on the GPU. Returns the minutes waited.
    A run of another session keeps its card; this run starts after it."""
    me = os.getpid()
    t0 = time.time()
    while True:
        busy = []
        try:
            out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=10).stdout
        except Exception:
            return 0.0
        for line in out.strip().splitlines():
            pid, mem = [x.strip() for x in line.split(",")[:2]]
            if not pid.isdigit() or int(pid) == me:
                continue
            try:
                comm = open(f"/proc/{pid}/comm").read().strip()
            except OSError:
                continue
            if comm.startswith("python") and int("".join(c for c in mem if c.isdigit()) or 0) > limit_mib:
                busy.append(int(pid))
        if not busy:
            return round((time.time() - t0) / 60, 1)
        if time.time() - t0 > max_minutes * 60:
            raise SystemExit(f"GPU still held by python processes {busy} after {max_minutes} min")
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
