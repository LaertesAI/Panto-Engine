"""Morning report of the panto sleep cycle: python dream_report.py TASK_DIR TAG

Writes <runs>/<TAG>/reports/<date>.md and prints it. Per night: released or not, change per gate set, bank size,
pass rate of the practice answers, dream count. Then the change of the current night base against the start model,
and the failed steps from ~/.cache/laertes/dream.log since the last report.
"""
import datetime
import json
import os
import sys


def load(p, default=None):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return default


def main(task_dir, tag):
    t = load(os.path.join(task_dir, "task.json"))
    runs = os.path.join(task_dir, t.get("runs", "runs"))
    d = os.path.join(runs, tag)
    st = load(os.path.join(d, "state.json"))
    out = os.path.join(d, "reports")
    os.makedirs(out, exist_ok=True)
    today = datetime.date.today().isoformat()
    seen = load(os.path.join(out, "seen.json"), {"nights": [], "log_bytes": 0})
    lines = [f"# Traumbericht {today}, Zyklus {tag}", ""]
    if not st:
        lines.append("Kein Zyklus: state.json fehlt.")
    else:
        new = [h for h in st["history"] if h["night"] not in seen["nights"]]
        lines.append(f"Nächte gesamt: {len(st['history'])}, neu seit dem letzten Bericht: {len(new)}. "
                     f"Aktuelle Basis: {os.path.basename(st['base'].rstrip('/'))}.")
        lines.append("")
        for h in new:
            n = h["night"]
            pr = load(os.path.join(d, f"night_{n}", "prepare.json"), {})
            ga = load(os.path.join(d, f"night_{n}", "gate.json"), {})
            lines.append(f"## Nacht {n}: {'freigegeben' if h['released'] else 'verworfen'}")
            lines.append(f"- Kandidaten {pr.get('candidates')}, bestanden {pr.get('passed')} "
                         f"({100 * pr.get('pass_rate', 0):.1f} %), Bank {pr.get('bank_before')} -> {pr.get('bank_after')}, "
                         f"Mischung {pr.get('mix')}")
            for s, v in sorted(ga.get("delta", {}).items()):
                lines.append(f"- {s}: {ga['base'][s]:.1f} -> {ga['new'][s]:.1f} ({v:+.1f})")
            lines.append(f"- schlechteste Menge {h['worst']:+.1f}, Mittel {h['mean']:+.1f}")
            lines.append("")
        evals = st.get("base_evals", {})
        if evals and st["history"]:
            first = st["history"][0]["base_in"]
            a = next((v for k, v in evals.items() if k.startswith(first + "|")), None)
            b = next((v for k, v in evals.items() if k.startswith(st["base"] + "|")), None)
            if a and b and a is not b:
                lines.append("## Gegen das Startmodell")
                for s in sorted(a):
                    if s in b:
                        lines.append(f"- {s}: {a[s]:.1f} -> {b[s]:.1f} ({b[s] - a[s]:+.1f})")
                lines.append("")
        seen["nights"] = [h["night"] for h in st["history"]]
    log = os.path.expanduser("~/.cache/laertes/dream.log")
    if os.path.exists(log):
        with open(log, encoding="utf-8", errors="replace") as f:
            f.seek(min(seen.get("log_bytes", 0), os.path.getsize(log)))
            tail = f.read()
            seen["log_bytes"] = f.tell()
        bad = [x for x in tail.splitlines() if "failed" in x or "Traceback" in x or "Error" in x]
        lines.append("## Fehler im Log" if bad else "Keine Fehler im Log.")
        lines += [f"- {x}" for x in bad[-10:]]
    text = "\n".join(lines) + "\n"
    open(os.path.join(out, f"{today}.md"), "w", encoding="utf-8").write(text)
    json.dump(seen, open(os.path.join(out, "seen.json"), "w"))
    print(text)


if __name__ == "__main__":
    main(*sys.argv[1:3])
