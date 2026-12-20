"""Stable grading interface for the SFT and DPO implementation.

Each function is a thin wrapper around the implementation in ``sma/``.

Documented choices:
* SFT loss reduction: mean over all unmasked response tokens in the batch.
* Labels are unshifted; the next-token shift happens inside ``sma.losses``.
* EOS is appended to each response before truncation to ``max_length``.
* Rows are right-padded to the longest row (<= max_length); order is preserved.
"""

from __future__ import annotations

import torch

from sma import batching, losses


def build_sft_batch(tokenizer, prompts, responses, max_length):
    """Return input_ids, attention_mask, and response-only labels."""

    return batching.build_sft_batch(tokenizer, list(prompts), list(responses), max_length)


def compute_response_logprobs(model, tokenizer, prompts, responses, max_length):
    """Return one summed response-token log-probability per input row."""

    batch = batching.build_sft_batch(tokenizer, list(prompts), list(responses), max_length)
    logps, _ = losses.sequence_logprobs(model, batch)
    return logps


def compute_sft_loss(model, tokenizer, prompts, responses, max_length):
    """Return a scalar response-only SFT loss (token-mean reduction)."""

    batch = batching.build_sft_batch(tokenizer, list(prompts), list(responses), max_length)
    loss, _ = losses.sft_loss_from_batch(model, batch)
    return loss


def build_dpo_batch(tokenizer, prompts, chosen_responses, rejected_responses, max_length):
    """Return separate response-masked LM batches for chosen and rejected rows."""

    return batching.build_dpo_batch(
        tokenizer, list(prompts), list(chosen_responses), list(rejected_responses), max_length
    )


def compute_dpo_loss_from_logps(
    policy_chosen_logps,
    policy_rejected_logps,
    reference_chosen_logps,
    reference_rejected_logps,
    beta,
):
    """Return the scalar mean DPO objective from per-example log probabilities."""

    return losses.dpo_loss_from_logps(
        torch.as_tensor(policy_chosen_logps),
        torch.as_tensor(policy_rejected_logps),
        torch.as_tensor(reference_chosen_logps),
        torch.as_tensor(reference_rejected_logps),
        beta,
    )["loss"]


def compute_dpo_loss(
    policy_model,
    reference_model,
    tokenizer,
    prompts,
    chosen_responses,
    rejected_responses,
    beta,
    max_length,
):
    """Return a scalar mean DPO loss with a frozen reference computation."""

    dpo_batch = batching.build_dpo_batch(
        tokenizer, list(prompts), list(chosen_responses), list(rejected_responses), max_length
    )
    out = losses.dpo_forward(
        policy_model, reference_model, dpo_batch, beta,
        concatenated=False, pad_id=batching._pad_id(tokenizer),
    )
    return out["loss"]
