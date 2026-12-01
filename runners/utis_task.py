"""Panto Task definition for Utis (Privacy & PII Redaction in DE/EN + Code Secrets)."""
import json
from panto.task import Task

SYSTEM = (
    "You are Utis, a privacy scanner. Find every secret and PII span in the text and return ONLY a JSON array "
    'of {"text": "...", "type": "..."} objects. Return [] when the text is clean.'
)


def _extract_spans(raw):
    text = raw.split("</think>")[-1].strip()
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start:
        return set()
    try:
        items = json.loads(text[start:end + 1])
    except Exception:
        return set()
    out = set()
    if isinstance(items, list):
        for it in items:
            if isinstance(it, dict) and it.get("text"):
                out.add((str(it["text"]).strip(), str(it.get("type", "")).upper().strip()))
    return out


class UtisTask(Task):
    def prompt(self, tok, row, think=True):
        msgs = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": row["prompt"]},
        ]
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=think)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def target(self, row, think=True):
        ans = row["target"].strip()
        return f"<think>\n</think>\n{ans}" if think else ans

    def score(self, row, pred):
        gold = _extract_spans(row["target"])
        got = _extract_spans(pred)
        if not gold and not got:
            return {"call_ok": True, "f1": 1.0}
        tp = len(gold & got)
        prec = tp / len(got) if got else 0.0
        rec = tp / len(gold) if gold else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {"call_ok": f1 >= 0.85, "f1": round(f1, 4)}
