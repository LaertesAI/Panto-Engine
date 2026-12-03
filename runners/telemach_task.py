"""Panto Task definition for Telemach (Coder & Agentic Patching)."""
import ast
import re
from collections import Counter
from panto.task import Task

SYSTEM = (
    "You are Telemach, a concise coding agent inside Penelope. "
    "Return exact, minimal code or unified diffs. Never invent paths, skip filler prose."
)

_CODE_BLOCK_RE = re.compile(r"```[a-zA-Z0-9_+-]*\n([\s\S]*?)```")
_TOK_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|==|!=|<=|>=|->|=>|::|[{}()\[\].,:;+\-*/%=<>!&|^~]")


def _extract_code(text: str) -> str:
    clean = text.split("</think>")[-1].strip()
    blocks = _CODE_BLOCK_RE.findall(clean)
    if blocks:
        return "\n".join(b.strip() for b in blocks if b.strip()).strip()
    return clean


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _token_f1(pred: str, gold: str) -> float:
    pt = _TOK_RE.findall(pred)
    gt = _TOK_RE.findall(gold)
    if not pt or not gt:
        return 0.0
    pc, gc = Counter(pt), Counter(gt)
    overlap = sum((pc & gc).values())
    if overlap == 0:
        return 0.0
    prec = overlap / len(pt)
    rec = overlap / len(gt)
    return 2.0 * prec * rec / (prec + rec)


def _looks_python(code: str) -> bool:
    return bool(re.search(r"^\s*(def |class |import |from .+ import )", code, re.M))


def _is_valid_python(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def _looks_diff(text: str) -> bool:
    return ("@@ " in text and ("--- " in text or "+++ " in text)) or (
        any(l.startswith("+") and not l.startswith("+++") for l in text.splitlines())
        and any(l.startswith("-") and not l.startswith("---") for l in text.splitlines())
    )


def _diff_changed_lines(text: str) -> str:
    lines = []
    for l in text.splitlines():
        if (l.startswith("+") and not l.startswith("+++")) or (l.startswith("-") and not l.startswith("---")):
            lines.append(l[1:].strip())
    return "\n".join(lines)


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
        gold_raw = (row.get("target") or "").strip()
        if not gold_raw:
            return {"call_ok": False, "code_f1": 0.0, "syntax_ok": False}

        pred_code = _extract_code(pred or "")
        gold_code = _extract_code(gold_raw)
        if not pred_code:
            return {"call_ok": False, "code_f1": 0.0, "syntax_ok": False}

        # Fast exact / normalized match
        if _norm_ws(pred_code) == _norm_ws(gold_code) or (len(gold_code) >= 20 and gold_code in pred_code):
            return {"call_ok": True, "code_f1": 1.0, "syntax_ok": True}

        # Unified diff scoring: require valid diff lines + token F1 on changed lines
        if _looks_diff(gold_code):
            g_chg = _diff_changed_lines(gold_code)
            p_chg = _diff_changed_lines(pred_code) if _looks_diff(pred_code) else pred_code
            f1 = _token_f1(p_chg, g_chg)
            ok = _looks_diff(pred_code) and f1 >= 0.45
            return {"call_ok": ok, "code_f1": round(f1, 4), "syntax_ok": _looks_diff(pred_code)}

        # Python code scoring: require valid Python syntax (AST) + code token F1 >= 0.45
        if _looks_python(gold_code):
            syn = _is_valid_python(pred_code)
            f1 = _token_f1(pred_code, gold_code)
            ok = syn and f1 >= 0.45
            return {"call_ok": ok, "code_f1": round(f1, 4), "syntax_ok": syn}

        # General code (Rust/TS/JS/Shell/SQL): token F1 >= 0.48
        f1 = _token_f1(pred_code, gold_code)
        return {"call_ok": f1 >= 0.48, "code_f1": round(f1, 4), "syntax_ok": True}
