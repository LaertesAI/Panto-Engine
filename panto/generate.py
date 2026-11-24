"""Greedy decoding with a key-value cache, written out by hand so every step can be guarded and timed.

decode_batch: rows of one batch padded on the left, one forward pass per new token, a row stops when the task says
its answer is finished or when it writes an end token.
decode_one: one request, with the time to the first token, the decode speed and the number of new tokens.
"""
import time

import torch

from .gpu import sync
from .models import end_ids


@torch.no_grad()
def decode_batch(model, tok, prompts, task, think=True, guards=None, max_new=160):
    dev = next(model.parameters()).device
    ids = [tok(p, add_special_tokens=False).input_ids for p in prompts]
    L = max(len(x) for x in ids)
    B = len(ids)
    inp = torch.full((B, L), tok.pad_token_id, dtype=torch.long)
    att = torch.zeros((B, L), dtype=torch.long)
    for i, x in enumerate(ids):
        inp[i, L - len(x):] = torch.tensor(x)
        att[i, L - len(x):] = 1
    inp, att = inp.to(dev), att.to(dev)
    pos = (att.cumsum(-1) - 1).clamp(min=0)
    ends = set(end_ids(tok))
    out = model(input_ids=inp, attention_mask=att, position_ids=pos, use_cache=True, logits_to_keep=1)
    cache, logits = out.past_key_values, out.logits[:, -1].float()
    gen = [[] for _ in range(B)]
    texts = [""] * B
    done = [False] * B
    ended = [False] * B
    last_pos = pos[:, -1:]
    for step in range(max_new):
        nxt = []
        for b in range(B):
            if done[b]:
                nxt.append(tok.pad_token_id)
                continue
            if guards is not None and guards[b] is not None:
                guards[b].filter(texts[b], logits[b])
            t = int(logits[b].argmax())
            if t in ends:
                done[b], ended[b] = True, True
                nxt.append(tok.pad_token_id)
                continue
            gen[b].append(t)
            texts[b] = tok.decode(gen[b], skip_special_tokens=True)
            if task.finished(texts[b], think):
                done[b] = True
            nxt.append(t)
        if all(done):
            break
        step_ids = torch.tensor(nxt, device=dev).unsqueeze(1)
        att = torch.cat([att, torch.ones((B, 1), dtype=att.dtype, device=dev)], dim=1)   # finished rows are ignored
        last_pos = last_pos + 1
        out = model(input_ids=step_ids, attention_mask=att, position_ids=last_pos, past_key_values=cache, use_cache=True)
        cache, logits = out.past_key_values, out.logits[:, -1].float()
    return [dict(output=texts[b], ended=ended[b] or task.finished(texts[b], think), new_tokens=len(gen[b]))
            for b in range(B)]


@torch.no_grad()
def decode_one(model, tok, prompt, task, think=True, guard=None, max_new=160):
    """One request alone. Returns output, new_tokens, prompt_tokens, ttft_s (prefill and first token), total_s,
    decode_tok_s (tokens after the first per second)."""
    dev = next(model.parameters()).device
    ids = torch.tensor([tok(prompt, add_special_tokens=False).input_ids], device=dev)
    ends = set(end_ids(tok))
    sync()
    t0 = time.perf_counter()
    out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
    cache, logits = out.past_key_values, out.logits[0, -1].float()
    gen, text, ttft = [], "", None
    for step in range(max_new):
        if guard is not None:
            guard.filter(text, logits)
        t = int(logits.argmax())
        if ttft is None:
            sync()
            ttft = time.perf_counter() - t0
        if t in ends:
            break
        gen.append(t)
        text = tok.decode(gen, skip_special_tokens=True)
        if task.finished(text, think):
            break
        out = model(input_ids=torch.tensor([[t]], device=dev), past_key_values=cache, use_cache=True)
        cache, logits = out.past_key_values, out.logits[0, -1].float()
    sync()
    total = time.perf_counter() - t0
    dec = (len(gen) - 1) / (total - ttft) if len(gen) > 1 and total > ttft else 0.0
    return dict(output=text, new_tokens=len(gen), prompt_tokens=int(ids.shape[1]), ttft_s=round(ttft, 4),
                total_s=round(total, 4), decode_tok_s=round(dec, 1))


def batches_by_length(lens, batch_size, token_budget):
    """Index batches, short prompts first. A batch holds at most batch_size prompts and token_budget padded tokens."""
    order = sorted(range(len(lens)), key=lambda i: lens[i])
    out, i = [], 0
    while i < len(order):
        bs = batch_size
        while bs > 1 and lens[order[min(i + bs, len(order)) - 1]] * bs > token_budget:
            bs -= 1
        out.append(order[i:i + bs])
        i += bs
    return out
