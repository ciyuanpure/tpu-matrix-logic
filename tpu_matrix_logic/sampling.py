"""Top-k / top-p filtering without a second vocabulary-wide sort.

    reference   topk, scatter K, softmax, sort V, cumsum V, scatter V, softmax
    indexed     topk, scatter K, softmax, gather K, cumsum K, scatter K, softmax
    one-hot     topk, one-hot K x V, (1,K)@(K,V), softmax, where+sum, cumsum K,
                (1,K)@(K,V), softmax

After top-k only K entries are alive, so the top-p cut needs those K and not a
sort of the whole vocabulary. (The top-k itself may still be one: torch_xla 2.9
hands torch.topk to XLA as a full sort plus a slice.)

All three return the same probabilities, with two exceptions:

- The cut falls between two equal probabilities. Which one survives depends on
  the order an unstable sort happens to give them. top_p_ties reports those
  rows; they are rare in FP32 and common in BF16.
- On a GPU, cumsum over V entries can round differently from cumsum over K. In
  BF16 and FP16 that can move the cut, by one entry at top_k = 50 and by ten or
  more when top_k is in the hundreds. In FP32 it is rare.

reference_probs is adapted from moss_tts_delay/inference_utils.py in MOSS-TTS at
6d24d68 (Apache-2.0, Copyright 2026 OpenMOSS team. All rights reserved.).
Changed: top-k and top-p in one function, without in-place writes. See NOTICE.
"""
import torch

from .ops import lookup_real, one_hot, prefers_dense, scatter_mask

NEG_INF = -float('inf')


def _drop_after(probabilities, top_p):
    """True for every entry after the one that crosses top_p; the first always stays."""
    over = torch.cumsum(probabilities, dim=-1) > top_p
    return torch.cat((torch.zeros_like(over[..., :1]), over[..., :-1]), -1)


def _has_top_p(top_p):
    return top_p is not None and top_p < 1


def reference_probs(logits, top_k, top_p):
    """The usual implementation: sort the vocabulary, cut, scatter the mask back."""
    if top_k is not None and top_k > 0:
        values, indices = torch.topk(logits, min(top_k, logits.shape[-1]), dim=-1)
        logits = torch.full_like(logits, NEG_INF).scatter(-1, indices, values)
    if _has_top_p(top_p):
        ordered, indices = torch.sort(torch.softmax(logits, dim=-1), descending=True, dim=-1)
        remove = torch.zeros_like(logits, dtype=torch.bool).scatter(
            -1, indices, _drop_after(ordered, top_p))
        logits = torch.where(remove, NEG_INF, logits)
    return torch.softmax(logits, dim=-1)


def _one_hot_filter(logits, top_k, top_p):
    indices = torch.topk(logits, min(top_k, logits.shape[-1]), dim=-1).indices
    rows = one_hot(indices, logits.shape[-1])
    filtered = torch.where(scatter_mask(rows), logits, NEG_INF)
    if not _has_top_p(top_p):
        return filtered, None
    candidates = lookup_real(rows, torch.softmax(filtered, dim=-1))
    keep = ~_drop_after(candidates, top_p)
    return torch.where(scatter_mask(rows, keep), logits, NEG_INF), candidates


def _indexed_filter(logits, top_k, top_p):
    values, indices = torch.topk(logits, min(top_k, logits.shape[-1]), dim=-1)
    filtered = torch.full_like(logits, NEG_INF).scatter(-1, indices, values)
    if not _has_top_p(top_p):
        return filtered, None
    candidates = torch.softmax(filtered, dim=-1).gather(-1, indices)
    kept = values.masked_fill(_drop_after(candidates, top_p), NEG_INF)
    return filtered.scatter(-1, indices, kept), candidates


def top_k_top_p_probs(logits, top_k, top_p, *, dense=None):
    """Probabilities after top-k, then top-p: reference_probs, up to the exceptions above."""
    if top_k is None or top_k <= 0:
        return reference_probs(logits, top_k, top_p)
    use_dense = prefers_dense(logits, logits.shape[-1], dense)
    return torch.softmax((_one_hot_filter if use_dense else _indexed_filter)(logits, top_k, top_p)[0], dim=-1)


def top_p_ties(logits, top_k, top_p):
    """Rows where the top-p cut falls inside a group of equal probabilities."""
    if top_k is None or top_k <= 0 or not _has_top_p(top_p):
        return torch.zeros(logits.shape[:-1], dtype=torch.bool, device=logits.device)
    candidates = _indexed_filter(logits, top_k, top_p)[1]
    drop = _drop_after(candidates, top_p)
    return ((candidates[..., :-1] == candidates[..., 1:]) & ~drop[..., :-1] & drop[..., 1:]).any(-1)
