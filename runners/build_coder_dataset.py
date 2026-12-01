#!/usr/bin/env python3
"""Build Panto-ready datasets for Telemach (Coder & Agentic Patching).

Combines:
  1. Local workspace coding/eval JSONL files (optional via --local-root)
  2. Open-license HuggingFace coding datasets (streaming, via --hf):
     - bigcode/commitpackft (git diffs & commit instructions, permissive)
     - SWE-bench/SWE-smith-trajectories (agentic bash/edit/test loops)
     - m-a-p/CodeFeedback-Filtered-Instruction (multi-turn code + execution feedback)

Outputs: <out_dir>/train.jsonl, test_main.jsonl, sealed_final.jsonl
"""
import argparse
import hashlib
import json
import os
import random
import re

SECRET_RE = re.compile(
    r"(sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----)"
)


def _has_secret(text):
    return bool(SECRET_RE.search(text or ""))


def _row_id(prompt, target):
    return hashlib.sha256(f"{prompt}\n---\n{target}".encode("utf-8", errors="ignore")).hexdigest()[:16]


def load_local_datasets(local_root, max_rows=2000):
    """Harvest clean coding/task JSONL rows from local workspace paths."""
    candidates = [
        os.path.join(local_root, "prototypes", "14_eval_tasks", "tasks30.jsonl"),
        os.path.join(local_root, "intern", "paper91", "data", "train.jsonl"),
        os.path.join(local_root, "intern", "paper91", "data", "sft.jsonl"),
        os.path.join(local_root, "intern", "paper92", "tasks.jsonl"),
    ]
    out = []
    for path in candidates:
        if not os.path.isfile(path):
            continue
        src = os.path.relpath(path, local_root).replace("\\", "/")
        with open(path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                prompt = obj.get("prompt") or obj.get("instruction") or obj.get("request") or obj.get("task") or ""
                target = obj.get("target") or obj.get("output") or obj.get("response") or obj.get("solution") or ""
                if not isinstance(prompt, str) or not isinstance(target, str):
                    continue
                prompt, target = prompt.strip(), target.strip()
                if len(prompt) < 12 or len(target) < 8 or _has_secret(prompt) or _has_secret(target):
                    continue
                out.append({"id": _row_id(prompt, target), "source": f"local:{src}", "prompt": prompt, "target": target})
                if len(out) >= max_rows:
                    return out
    return out


def load_hf_commitpack(limit=4000, langs=("python", "rust", "javascript", "typescript")):
    from datasets import load_dataset
    out = []
    per_lang = max(1, limit // len(langs))
    for lang in langs:
        try:
            ds = load_dataset("bigcode/commitpackft", lang, split="train", streaming=True)
        except Exception as e:
            print(f"[WARN] commitpackft/{lang} skipped: {e}", flush=True)
            continue
        n = 0
        for row in ds:
            msg = (row.get("message") or row.get("subject") or "").strip()
            old = (row.get("old_contents") or "").strip()
            new = (row.get("new_contents") or "").strip()
            if not msg or not new or len(old) + len(new) > 6000:
                continue
            prompt = f"Language: {lang}\nTask: {msg}\n\nCurrent code:\n```{lang}\n{old}\n```\nReturn the updated code."
            if _has_secret(prompt) or _has_secret(new):
                continue
            out.append({"id": _row_id(prompt, new), "source": f"commitpackft:{lang}", "prompt": prompt, "target": new})
            n += 1
            if n >= per_lang:
                break
    return out


def load_hf_codefeedback(limit=3000):
    from datasets import load_dataset
    out = []
    try:
        ds = load_dataset("m-a-p/CodeFeedback-Filtered-Instruction", split="train", streaming=True)
    except Exception as e:
        print(f"[WARN] CodeFeedback skipped: {e}", flush=True)
        return out
    for row in ds:
        prompt = (row.get("query") or "").strip()
        target = (row.get("answer") or "").strip()
        if len(prompt) < 16 or len(target) < 20 or len(prompt) + len(target) > 6000:
            continue
        if _has_secret(prompt) or _has_secret(target):
            continue
        out.append({"id": _row_id(prompt, target), "source": "codefeedback", "prompt": prompt, "target": target})
        if len(out) >= limit:
            break
    return out


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build Panto coding datasets for Telemach.")
    ap.add_argument("--out", required=True, help="Output data directory")
    ap.add_argument("--local-root", default="", help="Optional local workspace root to harvest local JSONL tasks")
    ap.add_argument("--hf", action="store_true", help="Also stream open-license HuggingFace coding datasets")
    ap.add_argument("--commitpack-limit", type=int, default=4000)
    ap.add_argument("--codefeedback-limit", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    rows = []
    if args.local_root:
        local = load_local_datasets(args.local_root)
        print(f"Loaded {len(local)} local coding rows from {args.local_root}", flush=True)
        rows.extend(local)
    if args.hf:
        cp = load_hf_commitpack(args.commitpack_limit)
        print(f"Loaded {len(cp)} rows from bigcode/commitpackft", flush=True)
        rows.extend(cp)
        cf = load_hf_codefeedback(args.codefeedback_limit)
        print(f"Loaded {len(cf)} rows from CodeFeedback", flush=True)
        rows.extend(cf)

    # Deduplicate by content hash
    dedup = list({r["id"]: r for r in rows}.values())
    random.Random(args.seed).shuffle(dedup)
    n_test = min(300, max(1, len(dedup) // 10))
    n_sealed = min(200, max(1, len(dedup) // 20))
    sealed = dedup[:n_sealed]
    test = dedup[n_sealed:n_sealed + n_test]
    train = dedup[n_sealed + n_test:]

    write_jsonl(os.path.join(args.out, "train.jsonl"), train)
    write_jsonl(os.path.join(args.out, "test_main.jsonl"), test)
    write_jsonl(os.path.join(args.out, "sealed_final.jsonl"), sealed)
    print(f"Wrote train={len(train)}, test_main={len(test)}, sealed_final={len(sealed)} -> {args.out}")


if __name__ == "__main__":
    main()
