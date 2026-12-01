"""Domain & vocabulary distillation for Panto Engine.

Supports:
  1. Frequency-based vocabulary pruning (`prune_vocab`) keeping all special tokens, byte-fallback tokens,
     ASCII/code/infra tokens, and the top domain tokens up to `target_vocab`. Slices both `embed_tokens` and
     `lm_head` (handling tied or untied weights) and rewrites `tokenizer.json` cleanly with zero UNKs.
  2. Teacher-to-pruned-student soft-label projection (`remap_soft_labels`) so KL distillation (`--mode mix/soft`)
     works seamlessly between an unpruned Teacher (e.g. Qwen3-Coder-30B-A3B, 151k vocab) and a pruned Student
     (e.g. Qwen2.5-Coder-7B pruned to 49k vocab).
"""
import collections
import json
import os
import shutil

import torch

from .io import read_jsonl, write_json
from .models import cuda_dtype


def is_ascii_code_token(piece):
    """True for ASCII symbols, indentation, digits, and short Latin/code fragments we always want to preserve."""
    if not piece:
        return False
    # Single-byte / pure ASCII punctuation, brackets, operators, whitespace, digits
    if len(piece) <= 2 and all(ord(c) < 128 for c in piece):
        return True
    return False


def select_keep_ids(tok, texts, target_vocab=49152, keep_ascii=True):
    """Select sorted token IDs to keep up to `target_vocab`, always retaining special & byte-fallback tokens."""
    vocab_size = len(tok)
    if target_vocab <= 0 or target_vocab >= vocab_size:
        return list(range(vocab_size))

    counts = collections.Counter()
    for text in texts:
        if not text:
            continue
        for tid in tok.encode(text, add_special_tokens=False):
            counts[tid] += 1

    keep = set(int(i) for i in tok.all_special_ids if 0 <= int(i) < vocab_size)
    # Keep first 256 byte-level tokens so byte-level BPE never emits UNK on rare UTF-8 sequences.
    keep.update(range(min(256, vocab_size)))

    if keep_ascii:
        vocab = tok.get_vocab()
        for piece, tid in vocab.items():
            if 0 <= tid < vocab_size and is_ascii_code_token(piece):
                keep.add(int(tid))

    for tid, _ in counts.most_common():
        if len(keep) >= target_vocab:
            break
        if 0 <= tid < vocab_size:
            keep.add(int(tid))

    # If corpus was small and we haven't reached target_vocab, fill deterministically by lowest BPE merge rank (lowest ID).
    if len(keep) < target_vocab:
        for tid in range(vocab_size):
            if tid not in keep:
                keep.add(tid)
                if len(keep) >= target_vocab:
                    break

    return sorted(keep)


def slice_model_vocab(model, keep_ids):
    """Slice input embeddings and lm_head in-place to `keep_ids` and update `model.config.vocab_size`."""
    idx = torch.tensor(keep_ids, dtype=torch.long)
    in_emb = model.get_input_embeddings()
    out_emb = model.get_output_embeddings()
    tied = (out_emb is not None and in_emb.weight.data_ptr() == out_emb.weight.data_ptr())

    new_in = torch.nn.Embedding(len(keep_ids), in_emb.embedding_dim, dtype=in_emb.weight.dtype, device=in_emb.weight.device)
    with torch.no_grad():
        new_in.weight.copy_(in_emb.weight.index_select(0, idx.to(in_emb.weight.device)))
    model.set_input_embeddings(new_in)

    if out_emb is not None:
        if tied:
            new_out = torch.nn.Linear(out_emb.in_features, len(keep_ids), bias=(out_emb.bias is not None),
                                      dtype=out_emb.weight.dtype, device=out_emb.weight.device)
            new_out.weight = new_in.weight
            if out_emb.bias is not None:
                with torch.no_grad():
                    new_out.bias.copy_(out_emb.bias.index_select(0, idx.to(out_emb.bias.device)))
        else:
            new_out = torch.nn.Linear(out_emb.in_features, len(keep_ids), bias=(out_emb.bias is not None),
                                      dtype=out_emb.weight.dtype, device=out_emb.weight.device)
            with torch.no_grad():
                new_out.weight.copy_(out_emb.weight.index_select(0, idx.to(out_emb.weight.device)))
                if out_emb.bias is not None:
                    new_out.bias.copy_(out_emb.bias.index_select(0, idx.to(out_emb.bias.device)))
        model.set_output_embeddings(new_out)

    model.config.vocab_size = len(keep_ids)
    return model


def rewrite_fast_tokenizer(tok_dir, keep_ids, old_to_new):
    """Rewrite HuggingFace `tokenizer.json` (BPE model) so vocab & merges match `keep_ids` cleanly."""
    tj = os.path.join(tok_dir, "tokenizer.json")
    if not os.path.isfile(tj):
        return False
    data = json.load(open(tj, encoding="utf-8"))
    model = data.get("model", {})
    if model.get("type") != "BPE" or not isinstance(model.get("vocab"), dict):
        return False

    old_vocab = model["vocab"]
    new_vocab = {}
    kept_pieces = set()
    for piece, old_id in old_vocab.items():
        if old_id in old_to_new:
            new_vocab[piece] = old_to_new[old_id]
            kept_pieces.add(piece)
    model["vocab"] = new_vocab

    if isinstance(model.get("merges"), list):
        new_merges = []
        for m in model["merges"]:
            if isinstance(m, str):
                parts = m.split(" ")
                if len(parts) == 2 and parts[0] in kept_pieces and parts[1] in kept_pieces and (parts[0] + parts[1]) in kept_pieces:
                    new_merges.append(m)
            elif isinstance(m, list) and len(m) == 2:
                if m[0] in kept_pieces and m[1] in kept_pieces and (m[0] + m[1]) in kept_pieces:
                    new_merges.append(m)
        model["merges"] = new_merges

    if isinstance(data.get("added_tokens"), list):
        new_added = []
        for at in data["added_tokens"]:
            oid = at.get("id")
            if oid in old_to_new:
                at = dict(at)
                at["id"] = old_to_new[oid]
                new_added.append(at)
        data["added_tokens"] = new_added

    with open(tj, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    return True


def remap_soft_labels(soft_dict, old_to_new, fallback_id=0):
    """Project Teacher top-k soft labels (indices + logprobs) into a pruned Student vocabulary and renormalize."""
    remapped = {}
    for row_id, entry in soft_dict.items():
        old_ids = entry["ids"]
        new_ids = [old_to_new.get(int(t), fallback_id) for t in old_ids]
        tix = entry["topk_idx"]   # [M, K]
        tlp = entry["topk_logp"]  # [M, K]
        M, K = tix.shape
        new_tix = torch.full((M, K), fallback_id, dtype=tix.dtype)
        new_tlp = torch.full((M, K), -1e4, dtype=tlp.dtype)
        for m in range(M):
            kept_cols = []
            for k in range(K):
                oi = int(tix[m, k].item())
                if oi in old_to_new:
                    kept_cols.append((old_to_new[oi], float(tlp[m, k].item())))
            if not kept_cols:
                kept_cols = [(new_ids[m], 0.0)]
            lps = torch.tensor([x[1] for x in kept_cols], dtype=torch.float32)
            lps = torch.log_softmax(lps, dim=-1)
            for j, (ni, _) in enumerate(kept_cols[:K]):
                new_tix[m, j] = ni
                new_tlp[m, j] = float(lps[j].item())
        remapped[row_id] = {"ids": new_ids, "topk_idx": new_tix, "topk_logp": new_tlp}
    return remapped


def prune_vocab(model_id, data_files, out_dir, target_vocab=49152, keep_ascii=True, soft_in=None, soft_out=None):
    """Prune `model_id` vocabulary to `target_vocab` based on `data_files`, save pruned model + tokenizer + vocab_map.json."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    texts = []
    for path in data_files:
        if os.path.isfile(path):
            for r in read_jsonl(path):
                for key in ("prompt", "target", "request", "text", "instruction", "output"):
                    val = r.get(key)
                    if isinstance(val, str) and val:
                        texts.append(val)

    keep_ids = select_keep_ids(tok, texts, target_vocab=target_vocab, keep_ascii=keep_ascii)
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(keep_ids)}
    orig_vocab = len(tok)

    os.makedirs(out_dir, exist_ok=True)
    tok.save_pretrained(out_dir)
    rewritten = rewrite_fast_tokenizer(out_dir, keep_ids, old_to_new)

    dt = cuda_dtype("cpu") if not torch.cuda.is_available() else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dt)
    slice_model_vocab(model, keep_ids)
    # Update special token IDs in model.config / generation_config
    for attr in ("bos_token_id", "eos_token_id", "pad_token_id"):
        val = getattr(model.config, attr, None)
        if isinstance(val, int) and val in old_to_new:
            setattr(model.config, attr, old_to_new[val])
    model.save_pretrained(out_dir, safe_serialization=True)

    meta = {
        "base_model": model_id,
        "orig_vocab": orig_vocab,
        "pruned_vocab": len(keep_ids),
        "reduction_pct": round(100.0 * (1.0 - len(keep_ids) / max(1, orig_vocab)), 2),
        "tokenizer_rewritten": rewritten,
        "keep_ids": keep_ids,
    }
    write_json(os.path.join(out_dir, "vocab_map.json"), meta)

    if soft_in and os.path.isfile(soft_in) and soft_out:
        soft_dict = torch.load(soft_in, map_location="cpu")
        mapped = remap_soft_labels(soft_dict, old_to_new)
        os.makedirs(os.path.dirname(soft_out), exist_ok=True)
        torch.save(mapped, soft_out)
        meta["remapped_soft_labels"] = soft_out

    print(f"Vocab pruned: {orig_vocab} -> {len(keep_ids)} (-{meta['reduction_pct']}%) saved to {out_dir}", flush=True)
    return meta
