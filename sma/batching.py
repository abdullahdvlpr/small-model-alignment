"""Tokenisation and batching for SFT and DPO.

Conventions (shared by SFT, DPO, and the submission adapter):

* Prompt and response are tokenised separately with ``add_special_tokens=False``
  and concatenated, so the prompt/response boundary is exact.
* The tokenizer's EOS token is appended to every response *before* truncation,
  so a response cut at ``max_length`` may lose its EOS.
* Sequences are right-padded to the longest row in the batch (never beyond
  ``max_length``).
* ``labels`` are *unshifted* (Hugging Face convention): ``labels[t]`` is the
  target token at position ``t``; prompt and padding positions are ``-100``.
  The shift happens in :mod:`sma.losses`.
* The attention mask is built from real token positions, not from
  ``input_ids != pad_token_id``. This matters for Qwen, whose pad token is the
  same id as its EOS token.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch

IGNORE_INDEX = -100


def _encode(tokenizer, text: str) -> List[int]:
    """Encode text without special tokens, for HF and toy tokenizers alike."""
    if hasattr(tokenizer, "encode"):
        return list(tokenizer.encode(text, add_special_tokens=False))
    out = tokenizer(text, add_special_tokens=False)
    ids = out["input_ids"] if isinstance(out, dict) else out.input_ids
    return list(ids)


def _pad_id(tokenizer) -> int:
    pad = getattr(tokenizer, "pad_token_id", None)
    if pad is None:
        pad = getattr(tokenizer, "eos_token_id", None)
    return 0 if pad is None else int(pad)


def tokenize_pair(
    tokenizer,
    prompt: str,
    response: str,
    max_length: int,
    max_prompt_length: Optional[int] = None,
) -> Dict[str, List[int]]:
    """Return unpadded input_ids and labels for one prompt/response pair.

    If ``max_prompt_length`` is given, the prompt is left-truncated to that many
    tokens first (keeping its end, which contains the assistant header), so a
    long prompt can't crowd out the whole response. The adapter leaves it as
    ``None`` to match the plain truncation rule in the manual.
    """
    prompt_ids = _encode(tokenizer, prompt)
    if max_prompt_length is not None and len(prompt_ids) > max_prompt_length:
        prompt_ids = prompt_ids[-max_prompt_length:]
    response_ids = _encode(tokenizer, response)
    eos = getattr(tokenizer, "eos_token_id", None)
    if eos is not None:
        response_ids = response_ids + [int(eos)]

    input_ids = (prompt_ids + response_ids)[:max_length]
    labels = ([IGNORE_INDEX] * len(prompt_ids) + response_ids)[:max_length]
    return {"input_ids": input_ids, "labels": labels}


def collate(rows: Sequence[Dict[str, List[int]]], pad_id: int, width: Optional[int] = None) -> Dict[str, torch.Tensor]:
    """Right-pad rows to a common width, preserving row order."""
    width = max(width or 0, max(len(r["input_ids"]) for r in rows))
    input_ids, attention_mask, labels = [], [], []
    for r in rows:
        n = len(r["input_ids"])
        pad = width - n
        input_ids.append(r["input_ids"] + [pad_id] * pad)
        attention_mask.append([1] * n + [0] * pad)
        labels.append(r["labels"] + [IGNORE_INDEX] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def build_sft_batch(
    tokenizer,
    prompts: Sequence[str],
    responses: Sequence[str],
    max_length: int,
    max_prompt_length: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    if len(prompts) != len(responses):
        raise ValueError("prompts and responses must have the same length")
    rows = [tokenize_pair(tokenizer, p, r, max_length, max_prompt_length) for p, r in zip(prompts, responses)]
    return collate(rows, _pad_id(tokenizer))


def build_dpo_batch(
    tokenizer,
    prompts: Sequence[str],
    chosen_responses: Sequence[str],
    rejected_responses: Sequence[str],
    max_length: int,
    max_prompt_length: Optional[int] = None,
) -> Dict[str, Dict[str, torch.Tensor]]:
    """Return separate chosen/rejected LM batches with the same prompt formatting."""
    if not (len(prompts) == len(chosen_responses) == len(rejected_responses)):
        raise ValueError("prompts, chosen_responses and rejected_responses must align")
    return {
        "chosen": build_sft_batch(tokenizer, prompts, chosen_responses, max_length, max_prompt_length),
        "rejected": build_sft_batch(tokenizer, prompts, rejected_responses, max_length, max_prompt_length),
    }


def concat_dpo_batch(dpo_batch: Dict[str, Dict[str, torch.Tensor]], pad_id: int) -> Dict[str, torch.Tensor]:
    """Stack chosen rows then rejected rows into one batch (one forward pass)."""
    c, r = dpo_batch["chosen"], dpo_batch["rejected"]
    width = max(c["input_ids"].shape[1], r["input_ids"].shape[1])

    def pad_to(t: torch.Tensor, value: int) -> torch.Tensor:
        extra = width - t.shape[1]
        if extra == 0:
            return t
        return torch.cat([t, t.new_full((t.shape[0], extra), value)], dim=1)

    return {
        "input_ids": torch.cat([pad_to(c["input_ids"], pad_id), pad_to(r["input_ids"], pad_id)]),
        "attention_mask": torch.cat([pad_to(c["attention_mask"], 0), pad_to(r["attention_mask"], 0)]),
        "labels": torch.cat([pad_to(c["labels"], IGNORE_INDEX), pad_to(r["labels"], IGNORE_INDEX)]),
    }
