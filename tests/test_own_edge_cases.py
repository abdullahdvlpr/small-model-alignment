"""Extra checks beyond the public smoke tests: truncation, row order,
pad==eos tokenizers, exact numerics, and optimisation direction."""

from __future__ import annotations

import math

import torch
from torch import nn
from types import SimpleNamespace

import submission_adapter as adapter
from sma.batching import IGNORE_INDEX
from tests.toy_lm import ToyCausalLM, ToyTokenizer


class PadIsEosTokenizer(ToyTokenizer):
    """Mimics Qwen: pad token id == eos token id."""
    pad_token_id = 1


class NoEosTokenizer(ToyTokenizer):
    eos_token_id = None


class PositionalLM(nn.Module):
    """Tiny causal LM whose logits depend on the previous token (unlike ToyCausalLM)."""

    def __init__(self, vocab, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.table = nn.Parameter(torch.randn(vocab, vocab, generator=g))

    def forward(self, input_ids, attention_mask=None):
        return SimpleNamespace(logits=self.table[input_ids])


def brute_force_logp(model, tok, prompt, response, max_length):
    p = tok.encode(prompt)
    r = tok.encode(response) + ([tok.eos_token_id] if tok.eos_token_id is not None else [])
    ids = (p + r)[:max_length]
    logits = model(torch.tensor([ids])).logits[0].log_softmax(-1)
    total = 0.0
    for t in range(max(len(p), 1), len(ids)):
        total += logits[t - 1, ids[t]].item()
    return total


def test_logprobs_match_brute_force_with_mixed_lengths_and_order():
    tok = ToyTokenizer()
    model = PositionalLM(tok.vocab_size)
    prompts = ["Q: hi ", "A much longer prompt: ", "x"]
    responses = ["hello there", "ok", "zzz"]
    got = adapter.compute_response_logprobs(model, tok, prompts, responses, max_length=64)
    want = [brute_force_logp(model, tok, p, r, 64) for p, r in zip(prompts, responses)]
    torch.testing.assert_close(got, torch.tensor(want), rtol=1e-5, atol=1e-5)
    # reversing input reverses output (row order preserved)
    rev = adapter.compute_response_logprobs(model, tok, prompts[::-1], responses[::-1], max_length=64)
    torch.testing.assert_close(rev, got.flip(0))


def test_truncation_drops_eos_and_caps_width():
    tok = ToyTokenizer()
    b = adapter.build_sft_batch(tok, ["P: "], ["abcdef"], max_length=6)
    assert b["input_ids"].shape == (1, 6)
    assert b["labels"][0, 3:].tolist() == tok.encode("abc")  # EOS cut off
    assert tok.eos_token_id not in b["labels"][0].tolist()
    b2 = adapter.build_sft_batch(tok, ["P: "], ["abcdef"], max_length=10)
    assert b2["labels"][0, 9] == tok.eos_token_id  # exactly fits


def test_prompt_longer_than_max_length_gives_zero_response_tokens():
    tok = ToyTokenizer()
    model = PositionalLM(tok.vocab_size)
    b = adapter.build_sft_batch(tok, ["abcdefghij"], ["xy"], max_length=5)
    assert b["labels"].eq(IGNORE_INDEX).all()
    logp = adapter.compute_response_logprobs(model, tok, ["abcdefghij"], ["xy"], max_length=5)
    assert logp.item() == 0.0


def test_pad_equal_to_eos_keeps_eos_label_and_mask():
    tok = PadIsEosTokenizer()
    b = adapter.build_sft_batch(tok, ["Q: ", "Longer Q: "], ["a", "b"], max_length=32)
    # row 0 is padded with id 1 (== eos), but only its real EOS is labelled/attended
    row = 0
    n_real = len(tok.encode("Q: ")) + 2
    assert b["attention_mask"][row].sum() == n_real
    assert b["labels"][row, n_real - 1] == tok.eos_token_id
    assert b["labels"][row, n_real:].eq(IGNORE_INDEX).all()


def test_no_eos_tokenizer_works():
    tok = NoEosTokenizer()
    b = adapter.build_sft_batch(tok, ["Q: "], ["ab"], max_length=16)
    assert b["labels"][0].ne(IGNORE_INDEX).sum() == 2


def test_dpo_loss_matches_formula():
    pc, pr = torch.tensor([-3.0, -1.0]), torch.tensor([-4.0, -0.5])
    rc, rr = torch.tensor([-3.5, -1.2]), torch.tensor([-3.8, -0.9])
    beta = 0.1
    z = beta * ((pc - pr) - (rc - rr))
    want = torch.stack([-torch.log(torch.sigmoid(v)) for v in z]).mean()
    got = adapter.compute_dpo_loss_from_logps(pc, pr, rc, rr, beta)
    torch.testing.assert_close(got, want)


def test_dpo_loss_stable_for_extreme_values():
    big = torch.tensor([1e4]); zero = torch.tensor([0.0])
    loss = adapter.compute_dpo_loss_from_logps(zero, big, zero, zero, beta=1.0)
    assert torch.isfinite(loss) and math.isclose(loss.item(), 1e4, rel_tol=1e-4)


def test_dpo_step_increases_margin_and_reference_untouched():
    tok = ToyTokenizer()
    policy = PositionalLM(tok.vocab_size, seed=1)
    reference = PositionalLM(tok.vocab_size, seed=1)
    ref_before = reference.table.detach().clone()
    args = (tok, ["Pick: ", "Choose: "], ["good", "yes"], ["bad", "no"])
    opt = torch.optim.SGD(policy.parameters(), lr=1.0)
    first = adapter.compute_dpo_loss(policy, reference, *args, beta=0.5, max_length=32)
    torch.testing.assert_close(first, torch.log(torch.tensor(2.0)))  # identical models
    for _ in range(5):
        opt.zero_grad()
        loss = adapter.compute_dpo_loss(policy, reference, *args, beta=0.5, max_length=32)
        loss.backward()
        opt.step()
    last = adapter.compute_dpo_loss(policy, reference, *args, beta=0.5, max_length=32)
    assert last < first
    assert torch.equal(reference.table, ref_before)
    assert reference.table.grad is None


def test_dpo_batch_rows_and_shared_prompt_masking():
    tok = ToyTokenizer()
    b = adapter.build_dpo_batch(tok, ["Task: ", "Q: "], ["good", "y"], ["bad", "noooo"], max_length=16)
    for side, resp in (("chosen", ["good", "y"]), ("rejected", ["bad", "noooo"])):
        for i, p in enumerate(["Task: ", "Q: "]):
            n_p = len(tok.encode(p))
            assert b[side]["labels"][i, :n_p].eq(IGNORE_INDEX).all()
            assert b[side]["labels"][i, n_p : n_p + len(resp[i]) + 1].ne(IGNORE_INDEX).all()


def test_sft_loss_is_token_mean():
    tok = ToyTokenizer()
    model = PositionalLM(tok.vocab_size)
    prompts, responses = ["A: ", "B: "], ["x", "longer text"]
    loss = adapter.compute_sft_loss(model, tok, prompts, responses, max_length=32)
    logps = adapter.compute_response_logprobs(model, tok, prompts, responses, max_length=32)
    n = sum(len(r) + 1 for r in responses)
    torch.testing.assert_close(loss, -logps.sum() / n)
