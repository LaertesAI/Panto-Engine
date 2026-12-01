"""Panto Task definition for Telemach (Coder & Agentic Patching)."""
from panto.task import Task

SYSTEM = (
    "You are Telemach, a concise coding agent inside Penelope. "
    "Return exact, minimal code or unified diffs. Never invent paths, skip filler prose."
)


class TelemachTask(Task):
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
        pred_clean = pred.split("</think>")[-1].strip()
        gold = row["target"].strip()
        if not gold:
            return {"call_ok": False}
        ok = pred_clean == gold or (len(gold) >= 20 and gold in pred_clean)
        return {"call_ok": ok}
