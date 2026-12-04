"""Panto Task definition for Telemach (Coder & Agentic Patching) with Execution-Verified RLVR."""
import ast
import os
import re
import subprocess
import sys
import tempfile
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


def _run_humaneval_test(prompt: str, pred_code: str, entry_point: str, test_code: str, timeout_s: float = 2.5) -> bool:
    """Execute a HumanEval/HumanEval+ candidate in an isolated subprocess."""
    # If pred_code already defines the function, use it directly; otherwise append as body to prompt.
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", pred_code, re.M):
        full_src = f"{pred_code}\n\n{test_code}\n\ncheck({entry_point})\n"
    else:
        indented = "\n".join(("    " + l if l.strip() and not l.startswith(" ") else l) for l in pred_code.splitlines())
        full_src = f"{prompt}\n{indented}\n\n{test_code}\n\ncheck({entry_point})\n"
    if not _is_valid_python(full_src):
        return False
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(full_src)
        path = tf.name
    try:
        r = subprocess.run([sys.executable, "-I", path], capture_output=True, text=True, timeout=timeout_s)
        return r.returncode == 0
    except Exception:
        return False
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def _run_io_tests(pred_code: str, tests: list, timeout_s: float = 2.0) -> tuple[bool, int, int]:
    """Execute stdin/stdout unit tests (APPS/TACO style) in an isolated subprocess."""
    if not tests or not _is_valid_python(pred_code):
        return False, 0, len(tests)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(pred_code)
        path = tf.name
    passed = 0
    try:
        for tc in tests:
            inp = str(tc.get("in", ""))
            exp = str(tc.get("out", "")).strip()
            try:
                r = subprocess.run(
                    [sys.executable, "-I", path],
                    input=inp, capture_output=True, text=True, timeout=timeout_s,
                )
            except Exception:
                break
            if r.returncode != 0:
                break
            got = (r.stdout or "").strip()
            if got == exp or _norm_ws(got) == _norm_ws(exp):
                passed += 1
            else:
                break
        return passed == len(tests), passed, len(tests)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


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
        pred_code = _extract_code(pred or "")
        if not pred_code:
            return {"call_ok": False, "code_f1": 0.0, "syntax_ok": False, "exec_verified": False}

        # 1. Execution-Verified HumanEval / HumanEval+ unit test
        if row.get("test") and row.get("entry_point"):
            ok = _run_humaneval_test(row.get("prompt", ""), pred_code, row["entry_point"], row["test"])
            return {"call_ok": ok, "code_f1": 1.0 if ok else 0.0, "syntax_ok": _is_valid_python(pred_code), "exec_verified": True}

        # 2. Execution-Verified APPS / TACO stdin-stdout unit tests
        if row.get("tests") and isinstance(row["tests"], list):
            ok, n_pass, n_tot = _run_io_tests(pred_code, row["tests"])
            return {
                "call_ok": ok,
                "code_f1": round(n_pass / max(1, n_tot), 4),
                "syntax_ok": _is_valid_python(pred_code),
                "exec_verified": True,
            }

        # 3. Fallback static scoring (Diff / Python AST+F1 / general Code F1)
        gold_raw = (row.get("target") or "").strip()
        if not gold_raw:
            return {"call_ok": False, "code_f1": 0.0, "syntax_ok": False, "exec_verified": False}
        gold_code = _extract_code(gold_raw)
        if _norm_ws(pred_code) == _norm_ws(gold_code) or (len(gold_code) >= 20 and gold_code in pred_code):
            return {"call_ok": True, "code_f1": 1.0, "syntax_ok": True, "exec_verified": False}
        if _looks_diff(gold_code):
            g_chg = _diff_changed_lines(gold_code)
            p_chg = _diff_changed_lines(pred_code) if _looks_diff(pred_code) else pred_code
            f1 = _token_f1(p_chg, g_chg)
            ok = _looks_diff(pred_code) and f1 >= 0.45
            return {"call_ok": ok, "code_f1": round(f1, 4), "syntax_ok": _looks_diff(pred_code), "exec_verified": False}
        if _looks_python(gold_code):
            syn = _is_valid_python(pred_code)
            f1 = _token_f1(pred_code, gold_code)
            return {"call_ok": syn and f1 >= 0.45, "code_f1": round(f1, 4), "syntax_ok": syn, "exec_verified": False}
        f1 = _token_f1(pred_code, gold_code)
        return {"call_ok": f1 >= 0.48, "code_f1": round(f1, 4), "syntax_ok": True, "exec_verified": False}
