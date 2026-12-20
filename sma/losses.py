"""Response-only log probabilities, SFT loss, and the DPO objective."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from .batching import IGNORE_INDEX


def model_device(model) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:  # pragma: no cover - parameterless model
        return torch.device("cpu")


def token_logprobs(logits: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-token log p(label) for next-token prediction.

    ``logits[:, t]`` predicts ``labels[:, t + 1]``. Returns ``(logps, mask)``
    with shape ``(batch, seq_len - 1)``; masked positions have logp 0.
    Computed in fp32 through ``cross_entropy`` so the full-vocabulary
    log-softmax is never kept around (Qwen's vocab is ~152k).
    """
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    mask = shift_labels.ne(IGNORE_INDEX)
    safe_labels = shift_labels.masked_fill(~mask, 0)
    # One row at a time: the fp32 copy of a full (batch, 512, 152k) logits
    # tensor is several GB and caused OOM on a 15 GB T4. Per row it is ~0.3 GB.
    nll = torch.stack([
        F.cross_entropy(shift_logits[i].float(), safe_labels[i], reduction="none")
        for i in range(shift_logits.size(0))
    ])
    logps = (-nll) * mask
    return logps, mask


def forward_logits(model, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    device = model_device(model)
    out = model(
        input_ids=batch["input_ids"].to(device),
        attention_mask=batch["attention_mask"].to(device),
    )
    return out.logits


def sequence_logprobs(model, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Summed response-token log-probs per row, and response-token counts."""
    logits = forward_logits(model, batch)
    labels = batch["labels"].to(logits.device)
    logps, mask = token_logprobs(logits, labels)
    return logps.sum(-1), mask.sum(-1)


def sft_loss_from_batch(model, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Token-mean NLL over all unmasked response tokens in the batch.

    Returns ``(loss, n_tokens)``. This is the reduction used throughout the
    project (documented in the report).
    """
    logits = forward_logits(model, batch)
    labels = batch["labels"].to(logits.device)
    logps, mask = token_logprobs(logits, labels)
    n_tokens = mask.sum()
    loss = -logps.sum() / n_tokens.clamp_min(1)
    return loss, n_tokens


def dpo_loss_from_logps(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    reference_chosen_logps: torch.Tensor,
    reference_rejected_logps: torch.Tensor,
    beta: float,
) -> Dict[str, torch.Tensor]:
    """DPO objective plus the implicit-reward diagnostics.

    loss = -log sigmoid(beta * [(pi_w - pi_l) - (ref_w - ref_l)]), batch mean.
    ``logsigmoid`` is used for numerical stability.
    """
    ref_c = reference_chosen_logps.to(policy_chosen_logps.device, policy_chosen_logps.dtype)
    ref_r = reference_rejected_logps.to(policy_chosen_logps.device, policy_chosen_logps.dtype)
    pol_r = policy_rejected_logps.to(policy_chosen_logps.device)

    chosen_rewards = beta * (policy_chosen_logps - ref_c)
    rejected_rewards = beta * (pol_r - ref_r)
    logits = chosen_rewards - rejected_rewards
    losses = -F.logsigmoid(logits)
    return {
        "loss": losses.mean(),
        "losses": losses,
        "chosen_rewards": chosen_rewards.detach(),
        "rejected_rewards": rejected_rewards.detach(),
        # strict '>' as specified: tied rewards count as incorrect
        "reward_accuracy": (chosen_rewards > rejected_rewards).float().mean().detach(),
        "reward_margin": (chosen_rewards - rejected_rewards).mean().detach(),
    }


def dpo_forward(
    policy_model,
    reference_model,
    dpo_batch: Dict[str, Dict[str, torch.Tensor]],
    beta: float,
    concatenated: bool = True,
    pad_id: int = 0,
) -> Dict[str, torch.Tensor]:
    """Full DPO step: policy with grad, reference under ``no_grad``.

    With ``concatenated=True`` chosen and rejected rows go through each model in
    a single forward pass (same result, fewer kernel launches).
    """
    from .batching import concat_dpo_batch

    n = dpo_batch["chosen"]["input_ids"].shape[0]
    if concatenated:
        both = concat_dpo_batch(dpo_batch, pad_id)
        pol, _ = sequence_logprobs(policy_model, both)
        with torch.no_grad():
            ref, _ = sequence_logprobs(reference_model, both)
        pol_c, pol_r = pol[:n], pol[n:]
        ref_c, ref_r = ref[:n], ref[n:]
    else:
        pol_c, _ = sequence_logprobs(policy_model, dpo_batch["chosen"])
        pol_r, _ = sequence_logprobs(policy_model, dpo_batch["rejected"])
        with torch.no_grad():
            ref_c, _ = sequence_logprobs(reference_model, dpo_batch["chosen"])
            ref_r, _ = sequence_logprobs(reference_model, dpo_batch["rejected"])
    out = dpo_loss_from_logps(pol_c, pol_r, ref_c.detach(), ref_r.detach(), beta)
    out.update(policy_chosen_logps=pol_c.detach(), policy_rejected_logps=pol_r.detach())
    return out
