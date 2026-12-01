#!/usr/bin/env python3
"""Build Panto-ready datasets for Utis (Privacy & PII Redaction: DE/EN + Code Secrets).

Combines:
  1. Built-in synthetic German + Developer-Secret generator (100% synthetic, zero real user data)
  2. Open-license HuggingFace PII datasets (streaming, via --hf):
     - ai4privacy/pii-masking-400k (multilingual DE/EN PII)
     - gretelai/gretel-pii-masking-en-v1 (domain documents)
     - bigcode/bigcode-pii-dataset-training (code & developer secrets)

Outputs: <out_dir>/train.jsonl, test_de.jsonl, test_code.jsonl, sealed_final.jsonl
"""
import argparse
import hashlib
import json
import os
import random


NAMES = ["Lukas Weber", "Hannah Fischer", "Jonas Becker", "Mia Hoffmann", "Felix Wagner", "Lea Schäfer", "Noah Koch", "Emma Bauer"]
CITIES = ["Berlin", "München", "Hamburg", "Köln", "Frankfurt", "Stuttgart", "Leipzig", "Dresden"]
STREETS = ["Hauptstraße", "Bahnhofstraße", "Gartenweg", "Lindenallee", "Schillerstraße", "Goetheweg"]
DOMAINS = ["example.de", "musterfirma.de", "werkbank.io", "nordtech.de"]


def _row_id(prompt, target):
    return hashlib.sha256(f"{prompt}\n---\n{target}".encode("utf-8", errors="ignore")).hexdigest()[:16]


def synth_de_pii(rng, n=600):
    rows = []
    for i in range(n):
        if i % 5 == 0:
            # Clean negative example (no PII)
            text = f"Die Build-Pipeline lief in {rng.randint(4, 95)} Sekunden durch. Alle {rng.randint(10, 400)} Tests bestanden."
            rows.append({"id": _row_id(text, "[]"), "source": "synth:de_clean", "prompt": text, "target": "[]"})
            continue
        name = rng.choice(NAMES)
        city = rng.choice(CITIES)
        street = f"{rng.choice(STREETS)} {rng.randint(1, 140)}"
        plz = f"{rng.randint(10115, 99998)}"
        email = f"{name.lower().replace(' ', '.').replace('ä', 'ae')}@{rng.choice(DOMAINS)}"
        iban = f"DE{rng.randint(10, 99)} {rng.randint(1000, 9999)} {rng.randint(1000, 9999)} {rng.randint(1000, 9999)} {rng.randint(1000, 9999)} {rng.randint(10, 99)}"
        phone = f"+49 17{rng.randint(0, 9)} {rng.randint(1000000, 9999999)}"
        text = (
            f"Bitte Rechnung an {name}, {street}, {plz} {city} senden. "
            f"Kontakt: {email} oder {phone}. Erstattung auf IBAN {iban}."
        )
        spans = [
            {"text": name, "type": "PERSON"},
            {"text": f"{street}, {plz} {city}", "type": "ADDRESS"},
            {"text": email, "type": "EMAIL"},
            {"text": phone, "type": "PHONE"},
            {"text": iban, "type": "IBAN"},
        ]
        target = json.dumps(spans, ensure_ascii=False)
        rows.append({"id": _row_id(text, target), "source": "synth:de_pii", "prompt": text, "target": target})
    return rows


def synth_code_secrets(rng, n=600):
    alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    rows = []
    for i in range(n):
        if i % 5 == 0:
            text = 'export RUST_LOG=info\nDATABASE_URL="postgres://localhost:5432/app_dev"\nPORT=8080'
            rows.append({"id": _row_id(text, "[]"), "source": "synth:code_clean", "prompt": text, "target": "[]"})
            continue
        tok_a = "sk-proj-" + "".join(rng.choice(alphabet) for _ in range(32))
        tok_b = "ghp_" + "".join(rng.choice(alphabet) for _ in range(36))
        pw = "P@ss" + "".join(rng.choice(alphabet) for _ in range(12))
        email = f"deploy-{rng.randint(1, 99)}@{rng.choice(DOMAINS)}"
        text = (
            f"# .env.prod\nOPENAI_API_KEY={tok_a}\nGITHUB_TOKEN={tok_b}\n"
            f"DB_PASSWORD={pw}\nADMIN_EMAIL={email}"
        )
        spans = [
            {"text": tok_a, "type": "API_KEY"},
            {"text": tok_b, "type": "API_KEY"},
            {"text": pw, "type": "PASSWORD"},
            {"text": email, "type": "EMAIL"},
        ]
        target = json.dumps(spans, ensure_ascii=False)
        rows.append({"id": _row_id(text, target), "source": "synth:code_secrets", "prompt": text, "target": target})
    return rows


def _hf_iter(dataset, config, split, limit):
    try:
        from datasets import load_dataset
        ds = load_dataset(dataset, config, split=split, streaming=True) if config else load_dataset(dataset, split=split, streaming=True)
        for i, row in enumerate(ds):
            if i >= limit:
                break
            yield row
        return
    except ImportError:
        pass
    import urllib.parse
    import urllib.request
    offset, page = 0, 100
    while offset < limit:
        length = min(page, limit - offset)
        params = {"dataset": dataset, "config": config or "default", "split": split, "offset": offset, "length": length}
        url = "https://datasets-server.huggingface.co/rows?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={"User-Agent": "laertes-panto/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        rows = data.get("rows") or []
        if not rows:
            break
        for item in rows:
            yield item.get("row", {})
        offset += len(rows)
        if len(rows) < length:
            break


def load_hf_ai4privacy(limit=4000, langs=("de", "en")):
    out = []
    try:
        for row in _hf_iter("ai4privacy/pii-masking-400k", None, "train", limit * 3):
            lang = (row.get("language") or "").lower()
            if langs and lang not in langs:
                continue
            text = (row.get("source_text") or "").strip()
            mask = row.get("privacy_mask") or []
            if not text or len(text) > 2500:
                continue
            spans = [{"text": m["value"], "type": str(m["label"]).upper()} for m in mask if isinstance(m, dict) and m.get("value")]
            target = json.dumps(spans, ensure_ascii=False)
            out.append({"id": _row_id(text, target), "source": f"ai4privacy:{lang}", "prompt": text, "target": target})
            if len(out) >= limit:
                break
    except Exception as e:
        print(f"[WARN] ai4privacy skipped: {e}", flush=True)
    return out


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build Panto privacy/PII datasets for Utis.")
    ap.add_argument("--out", required=True, help="Output data directory")
    ap.add_argument("--synth-de", type=int, default=600)
    ap.add_argument("--synth-code", type=int, default=600)
    ap.add_argument("--hf", action="store_true", help="Also stream ai4privacy/pii-masking-400k (DE+EN)")
    ap.add_argument("--hf-limit", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    de_rows = synth_de_pii(rng, args.synth_de)
    code_rows = synth_code_secrets(rng, args.synth_code)
    hf_rows = load_hf_ai4privacy(args.hf_limit) if args.hf else []

    rng.shuffle(de_rows)
    rng.shuffle(code_rows)
    test_de = de_rows[:120]
    test_code = code_rows[:120]
    sealed = de_rows[120:180] + code_rows[120:180]
    train = de_rows[180:] + code_rows[180:] + hf_rows
    rng.shuffle(train)

    write_jsonl(os.path.join(args.out, "train.jsonl"), train)
    write_jsonl(os.path.join(args.out, "test_de.jsonl"), test_de)
    write_jsonl(os.path.join(args.out, "test_code.jsonl"), test_code)
    write_jsonl(os.path.join(args.out, "sealed_final.jsonl"), sealed)
    print(f"Wrote train={len(train)}, test_de={len(test_de)}, test_code={len(test_code)}, sealed_final={len(sealed)} -> {args.out}")


if __name__ == "__main__":
    main()
