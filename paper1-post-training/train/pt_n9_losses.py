"""Paper 1 / N9-C, N9-E (D-092): candidate scoring by packed teacher forcing, and the auxiliary discrimination losses.

Scoring (unconstrained, teacher-forced; never the post-constraint vLLM log-probs)
  s_c = sum_t log p(y_c,t | prompt, y_c,<t) over the candidate's completion tokens "<name><|im_end|>" (the SFT target
  format; the terminator separates prefix-sharing names such as get_user / get_user_info). Summed, not length-normalised:
  it is the quantity greedy decoding ranks and the SFT loss of the gold is exactly -s_gold.
Packing (one forward per example instead of K)
  [prompt (L tokens)] [cand_1 tokens] ... [cand_M tokens]; cand_c token i has position id L + i and attends to the
  prompt and to cand_c's earlier tokens only (4D additive mask). Cost: one forward over L + sum_c |y_c| tokens; at
  K = 100 about +900 tokens on a ~2,300-token prompt. Pad rows attend to themselves only.
Losses (per tool example; NO_CALL examples get the SFT term only)
  infonce(S)  tau * [ -s_g / tau + logsumexp_{c in {g} u S}(s_c / tau) ]      E2: S = the item's loss negatives (<= 8)
  listwise    the same over all K candidates                                   E3: tau = 0.5 (tau = 1 ~ weighted SFT)
  total       ( sum_tok w_ex * nll_tok + lam * sum_ex aux_ex ) / N_tok         N_tok: supervised tokens in the batch
  E1: lam = 0, w = 1;  E1w: lam = 0, w = 1 + lam_E (tool examples);  E2 / E3: w = 1, lam = lam_E.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def dedupe(cands, gold):
    """drop candidates whose token sequence repeats an earlier one (the gold is always kept); returns (cands, gold, keep)"""
    seen, out, keep = {}, [], []
    order = [gold] + [i for i in range(len(cands)) if i != gold]
    for i in order:
        t = tuple(cands[i])
        if t in seen:
            continue
        seen[t] = len(out)
        out.append(cands[i])
        keep.append(i)
    return out, 0, keep


def pack_example(prompt, cands):
    """-> ids, pos, blocks [(start, end)], length; candidate blocks follow the prompt"""
    ids, pos, blocks = list(prompt), list(range(len(prompt))), []
    L = len(prompt)
    for c in cands:
        s = len(ids)
        ids += list(c)
        pos += list(range(L, L + len(c)))
        blocks.append((s, len(ids)))
    return ids, pos, blocks, L


def collate_packed(examples, pad_id, dtype=torch.float32):
    """examples: [{"prompt": [...], "cands": [[...], ...]}] -> batch tensors + gather index for every candidate token.

    returns input_ids [B,T], position_ids [B,T], attention_mask [B,1,T,T] (additive), and
      tok_b, tok_q (predictor position), tok_y (target id), tok_c (global candidate index) for all candidate tokens,
      cand_ex (example of each global candidate)."""
    packed = [pack_example(e["prompt"], e["cands"]) for e in examples]
    T = max(len(p[0]) for p in packed)
    B = len(examples)
    ids = torch.full((B, T), pad_id, dtype=torch.long)
    pos = torch.zeros((B, T), dtype=torch.long)
    allow = torch.zeros((B, T, T), dtype=torch.bool)
    tb, tq, ty, tc, cex = [], [], [], [], []
    g = 0
    for b, (i_, p_, blocks, L) in enumerate(packed):
        n = len(i_)
        ids[b, :n] = torch.tensor(i_)
        pos[b, :n] = torch.tensor(p_)
        allow[b, :L, :L] = torch.tril(torch.ones(L, L, dtype=torch.bool))
        for (s, e) in blocks:
            allow[b, s:e, :L] = True
            allow[b, s:e, s:e] = torch.tril(torch.ones(e - s, e - s, dtype=torch.bool))
            for k in range(s, e):
                tb.append(b)
                tq.append(L - 1 if k == s else k - 1)
                ty.append(i_[k])
                tc.append(g)
            cex.append(b)
            g += 1
        for k in range(n, T):
            allow[b, k, k] = True
            pos[b, k] = 0
    neg = torch.finfo(dtype).min
    mask = torch.zeros((B, 1, T, T), dtype=dtype).masked_fill(~allow[:, None], neg)
    L_ = lambda x: torch.tensor(x, dtype=torch.long)  # noqa: E731
    return {"input_ids": ids, "position_ids": pos, "attention_mask": mask, "tok_b": L_(tb), "tok_q": L_(tq), "tok_y": L_(ty),
            "tok_c": L_(tc), "cand_ex": L_(cex), "n_cands": g, "n_tokens": sum(len(p[0]) for p in packed)}


def token_logprobs(hidden, lm_head, b, q, y, chunk=256, checkpoint=True):
    """log p(y | position q of row b) without materialising [B,T,V] logits; chunked (and checkpointed when training)"""
    out = []
    for i in range(0, len(b), chunk):
        h = hidden[b[i:i + chunk], q[i:i + chunk]]
        yy = y[i:i + chunk]

        def f(h_, yy_=yy):
            lp = F.log_softmax(lm_head(h_).float(), dim=-1)
            return lp.gather(-1, yy_[:, None])[:, 0]
        out.append(torch.utils.checkpoint.checkpoint(f, h, use_reentrant=False) if (checkpoint and h.requires_grad) else f(h))
    return torch.cat(out) if out else hidden.new_zeros(0)


def candidate_scores(tok_lp, tok_c, n_cands):
    """s_c = sum of token log-probs per candidate"""
    return torch.zeros(n_cands, dtype=tok_lp.dtype, device=tok_lp.device).index_add(0, tok_c, tok_lp)


def softmax_ce(scores, gold, subset=None, tau=1.0):
    """tau * CE(softmax(s / tau)) of the gold over `subset` (indices into scores, gold included) or all"""
    s = scores if subset is None else scores[subset]
    gi = gold if subset is None else int((subset == gold).nonzero()[0, 0])
    return tau * (-(s[gi] / tau) + torch.logsumexp(s / tau, dim=0))


def pairwise_logistic(scores, gold, negs, margin=0.0, beta=1.0):
    """mean_j softplus(-(s_g - s_j - margin) / beta) * beta  (one-negative InfoNCE when margin = 0)"""
    d = scores[gold] - scores[negs] - margin
    return (beta * F.softplus(-d / beta)).mean()


def aux_loss(kind, scores, gold, negs=None, tau=1.0):
    if kind == "infonce":
        sub = torch.tensor([gold] + list(negs), dtype=torch.long, device=scores.device)
        return softmax_ce(scores, gold, sub, tau)
    if kind == "listwise":
        return softmax_ce(scores, gold, None, tau)
    raise ValueError(kind)
