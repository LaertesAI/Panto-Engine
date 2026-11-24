"""Stage 3: the teacher reads every training example with its own prompt (worked examples included) and the gold
target, in one forward pass. At every target token it keeps its top-k log probabilities (the soft labels) and
whether its most likely token equals the gold token. The teacher never writes free text here, so its labels always
line up with the gold tokens.

Outputs: <cache>/<run>/teacher_soft.pt  {id: {ids, topk_idx, topk_logp, agree}}
         <run>/teach.json               agreement per kind, rows where the teacher disagrees most (for the critic)
"""
import os
import time

import torch

from .generate import batches_by_length
from .gpu import Timer, log_job, peak_mib
from .io import now, read_jsonl, write_json
from .models import end_text, inner_and_head, load_teacher, load_tok


@torch.no_grad()
def run(task, run_dir, soft_path, think=True, topk=64, batch_size=8, token_budget=12000, limit=0, data_file=None):
    spec = task.spec
    t0 = time.time()
    data_file = data_file or os.path.join(spec.path("data"), spec["train_file"])
    rows = read_jsonl(data_file)
    if limit:
        rows = rows[:limit]
    tok = load_tok(spec["teacher"])
    eot = end_text(tok)
    model = load_teacher(spec["teacher"], spec.get("teacher_4bit", True))
    inner, head = inner_and_head(model)
    prompts = [tok(task.teacher_prompt(tok, r, think), add_special_tokens=False).input_ids for r in rows]
    answers = [tok(task.target(r, think) + eot, add_special_tokens=False).input_ids for r in rows]
    soft, agree_by_kind, worst = {}, {}, []
    torch.cuda.reset_peak_memory_stats()
    with Timer() as t:
        for idx in batches_by_length([len(p) + len(a) for p, a in zip(prompts, answers)], batch_size, token_budget):
            L = max(len(prompts[j]) + len(answers[j]) for j in idx)
            inp = torch.full((len(idx), L), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(idx), L), dtype=torch.long)
            for k, j in enumerate(idx):
                x = prompts[j] + answers[j]
                inp[k, :len(x)] = torch.tensor(x)
                att[k, :len(x)] = 1
            h = inner(input_ids=inp.cuda(), attention_mask=att.cuda()).last_hidden_state
            for k, j in enumerate(idx):
                p0, m = len(prompts[j]), len(answers[j])
                lp = torch.log_softmax(head(h[k, p0 - 1:p0 - 1 + m]).float(), -1)
                v, ix = lp.topk(topk, -1)
                hit = (ix[:, 0].cpu() == torch.tensor(answers[j]))
                agree = float(hit.float().mean())
                soft[rows[j]["id"]] = dict(ids=answers[j], topk_idx=ix.int().cpu(), topk_logp=v.half().cpu(), agree=agree)
                kind = rows[j].get("kind", "all")
                agree_by_kind.setdefault(kind, []).append(agree)
                worst.append((agree, rows[j]["id"]))
            if len(soft) % 400 < len(idx):
                print(f"teacher: {len(soft)}/{len(rows)} rows, {time.time() - t0:.0f} s", flush=True)
    torch.save(soft, soft_path)
    worst.sort()
    by_id = {r["id"]: r for r in rows}
    report = dict(stage="teach", time=now(), teacher=spec["teacher"], four_bit=spec.get("teacher_4bit", True),
                  rows=len(rows), seconds=round(t.s, 1), peak_mib=peak_mib(), topk=topk,
                  token_agreement={k: round(sum(v) / len(v), 4) for k, v in agree_by_kind.items()},
                  rows_all_tokens_agree=sum(1 for s in soft.values() if s["agree"] == 1.0),
                  lowest=[dict(id=i, agree=round(a, 3), request=by_id[i]["request"], gold=by_id[i]["gold"])
                          for a, i in worst[:25]])
    write_json(os.path.join(run_dir, "teach.json"), report)
    log_job(run_dir, "teach", time.time() - t0, rows=len(rows))
    return report
