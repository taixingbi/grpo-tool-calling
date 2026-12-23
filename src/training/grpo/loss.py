"""GRPO policy loss on token-level episodes (torch).

Only tokens with mask == 1 (sampled by the policy) receive log-probabilities and therefore gradient;
tool responses, prompts and template tokens never enter the loss. Logits are computed only at the
positions that predict policy tokens (hidden state at t-1 -> token t), which avoids materializing
full-vocabulary logits for 4-7k-token contexts.

Per policy token i of episode e with group-relative advantage A_e:
  ratio_i = exp(lp_i - lp_old_i)
  surr_i  = min(ratio_i * A_e, clip(ratio_i, 1-eps, 1+eps) * A_e)
  kl_i    = exp(lp_ref_i - lp_i) - (lp_ref_i - lp_i) - 1          (k3 estimator, >= 0)
  loss    = - sum_i (surr_i - beta * kl_i) / N_tokens               (token mean over the whole batch)
With one optimisation pass per batch (on-policy), lp_old is the policy's own log-probability before
the update; the trainer computes it in a separate no-grad pass and checks ratio == 1.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def policy_positions(mask: list[int]) -> list[int]:
    return [t for t in range(1, len(mask)) if mask[t]]


def seq_logprobs(causal_lm, ids: list[int], mask: list[int], device) -> torch.Tensor:
    """Log-probabilities of the policy tokens of one episode (1-D tensor, one value per mask==1 token).
    `causal_lm` is the (LoRA-injected) *ForCausalLM; gradient flows iff grad is enabled."""
    pos = policy_positions(mask)
    if not pos:
        return torch.zeros(0, device=device)
    x = torch.tensor([ids], device=device)
    h = causal_lm.model(input_ids=x).last_hidden_state[0]
    idx = torch.tensor([p - 1 for p in pos], device=device)
    logits = causal_lm.lm_head(h.index_select(0, idx)).float()
    tgt = torch.tensor([ids[p] for p in pos], device=device)
    return F.log_softmax(logits, dim=-1).gather(1, tgt[:, None]).squeeze(1)


def grpo_token_terms(lp, lp_old, lp_ref, adv: float, clip_eps: float = 0.2, beta: float = 0.04):
    ratio = torch.exp(lp - lp_old)
    a = torch.full_like(lp, float(adv))
    surr = torch.minimum(ratio * a, torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * a)
    d = lp_ref - lp
    kl = torch.exp(d) - d - 1
    clipped = ((ratio > 1 + clip_eps) & (a > 0)) | ((ratio < 1 - clip_eps) & (a < 0))
    return surr, kl, clipped


def episode_loss(lp, lp_old, lp_ref, adv, n_tokens_total: int, clip_eps=0.2, beta=0.04):
    surr, kl, clipped = grpo_token_terms(lp, lp_old, lp_ref, adv, clip_eps, beta)
    loss = -(surr - beta * kl).sum() / max(1, n_tokens_total)
    return loss, {"kl_sum": kl.detach().sum().item(), "clipped": clipped.sum().item(), "tokens": lp.numel()}
