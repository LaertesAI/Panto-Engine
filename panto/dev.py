"""The dev split: 300 to 500 rows drawn once with a fixed seed from the training file that stage 2 wrote.
Scan and edit score on dev and never on a frozen test set. A row that repeats a test request or holds a test slot
value is dropped before the draw, the same filter as stage 2. Training reads the file with --exclude-dev."""
import os
import random

from .io import read_jsonl, write_jsonl
from .report import filter_rows


def dev_path(spec):
    return os.path.join(spec.path("data"), spec.get("dev_file", "dev.jsonl"))


def sample_dev(task, rows, tests, n=400, seed=1):
    """n rows from rows, drawn with random.Random(seed) from the rows sorted by id. Same input, same seed, same rows."""
    pool, _ = filter_rows(task, sorted(rows, key=lambda r: r["id"]), tests)
    return random.Random(seed).sample(pool, min(n, len(pool)))


def dev_ids(spec):
    p = dev_path(spec)
    return {r["id"] for r in read_jsonl(p)} if os.path.exists(p) else set()


def write_dev(task, n=400, seed=1, force=False):
    spec = task.spec
    path = dev_path(spec)
    if os.path.exists(path) and not force:
        return path, None
    train = os.path.join(spec.path("data"), spec["train_file"])
    if not os.path.exists(train):
        raise SystemExit(f"{train} is missing: run panto filter first")
    tests = {k: read_jsonl(os.path.join(spec.path("data"), f)) for k, f in spec["test_sets"].items()}
    rows = sample_dev(task, read_jsonl(train), tests, n, seed)
    write_jsonl(path, rows)
    return path, rows
