# Instruction Tuning and DPO on Qwen2.5-0.5B — Final Report

> Fill every `⟨…⟩` from your own run files (`outputs/*/run_config.json`,
> `metrics.jsonl`, `checkpoint_info.json`, `outputs/eval/*_summary.json`,
> `report/results_tables.md`). The configuration values below are the script
> defaults. If you changed anything, update the tables and add a row to §3.
> Keep the report to 8 pages or fewer.

## 1. Repository, Models, and Data

- **Repository:** ⟨GitHub URL⟩
- **Base checkpoint:** `Qwen/Qwen2.5-0.5B` (SFT, both DPO runs); `HuggingFaceTB/SmolLM2-360M-Instruct` (LoRA-DPO).
- **Seed:** 42 for data shuffling, subset selection, training, and pair-order randomisation.

| Track | Source | Filtering | Train | Val | Eval set |
|---|---|---|---|---|---|
| SFT | `HuggingFaceH4/ultrachat_200k` (`train_sft` / `test_sft`) | first user turn + first assistant reply; empty rows dropped | ⟨30,000⟩ | ⟨1,000⟩ | — |
| HH-RLHF DPO | `Anthropic/hh-rlhf` (`train` / `test`) | single-turn only (exactly one Human and one Assistant turn); identical prompts; chosen ≠ rejected | ⟨15,000⟩ | ⟨1,000⟩ | `eval_sets/hh_rlhf_eval_300_seed42.json` (300) |
| UltraFeedback DPO | `HuggingFaceH4/ultrafeedback_binarized` (`train_prefs` / `test_prefs`) | single-turn; chosen ≠ rejected; score ties dropped | ⟨15,000⟩ | ⟨1,000⟩ | `eval_sets/alpaca_eval_300_seed42.json` (300; `random.Random(42).sample` over 805) |
| LoRA persona DPO | `data/persona_lora/ramsay_style_preferences.json` | 90/10 seeded split | ⟨198⟩ | ⟨22⟩ | `eval_sets/persona_style_eval_24.json` (24: cooking, coding, general help, safety) |

**Prompt format** (SFT, DPO, and evaluation of the Qwen models; written as a fixed string, not via `apply_chat_template`):

```
<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n
```

Each response is followed by the tokenizer EOS (`<|endoftext|>`), which is appended before truncation. Qwen's pad id equals its EOS id, so attention masks and labels are built from real token positions. SmolLM2 uses its own chat template through TRL.

## 2. Experimental Configuration

| | SFT | HH-RLHF DPO | UltraFeedback DPO | LoRA-DPO |
|---|---|---|---|---|
| Trainable params | full FT | full FT | full FT | LoRA r=16, α=32, dropout 0.05; q,k,v,o,gate,up,down (⟨N⟩ trainable = ⟨x⟩%) |
| Optimizer | AdamW (β=0.9/0.95) | RMSprop | RMSprop | AdamW (TRL default) |
| Peak LR / schedule | 2e-5, 3% warmup + cosine | 1e-6 fixed | 1e-6 fixed | 5e-5, 10% warmup + cosine |
| Weight decay | 0.1 (not on norms/biases) | 0 | 0 | TRL default (0) |
| Grad clip | 1.0 | 1.0 | 1.0 | TRL default (1.0) |
| Batch × accum = effective | 2 × 16 = 32 | 1 × 32 = 32 | 1 × 32 = 32 | 4 × 2 = 8 |
| Precision | fp32 weights, fp16 autocast, GradScaler | same; reference in fp16 | same | fp16 mixed |
| Max length (prompt) | 512 | 512 (256) | 512 (256) | 512 |
| Epochs / optimizer steps | 1 / ⟨937⟩ | 1 / ⟨468⟩ | 1 / ⟨468⟩ | 3 / ⟨N⟩ |
| β / reference | — | 0.1 / `outputs/sft/best` (step ⟨s⟩) | 0.1 / `outputs/sft/best` | 0.1 / frozen base (adapter disabled) |
| Checkpoint selection | lowest val loss | best val reward accuracy | best val reward accuracy | final |
| Seed | 42 | 42 | 42 | 42 |

**Generation (all comparisons):** greedy (temperature not used, no top-p), `max_new_tokens=512`, `repetition_penalty=1.1`, no n-gram constraint. Stops at `<|endoftext|>` or `<|im_end|>`. Settings are the same for every model within a comparison.

**SFT loss reduction:** mean over all unmasked response tokens in the batch (also in `submission_adapter.py`). With gradient accumulation, each micro-batch's token mean is divided by the accumulation steps.

## 3. Parameter Choices and Deviations

| Parameter | Guide | Final | Resource- or performance-driven | Evidence / effect |
|---|---|---|---|---|
| ⟨e.g. gradient checkpointing⟩ | off | ⟨on⟩ | resource | ⟨OOM at step …⟩ |
| ⟨e.g. DPO runs in parallel, one per GPU⟩ | policy cuda:0 / ref cuda:1 | ⟨both models on one GPU⟩ | resource | ⟨saved ~2 h; same metrics⟩ |
| Checkpoint dtype | — | fp16 safetensors | resource | halves disk; DPO policy recast to fp32 at load |

## 4. Training Behavior

![SFT](figures/sft_loss.png)
![DPO](figures/dpo_metrics.png)
![LoRA](figures/lora_dpo.png)

- **SFT:** val loss ⟨initial⟩ → ⟨best⟩ at step ⟨s⟩. ⟨Did train/val diverge? Was the best checkpoint final or earlier?⟩
- **DPO step 0:** loss ≈ ln 2 = 0.693 and rewards ≈ 0, as expected for identical policy and reference. Strict-`>` accuracy was ⟨0.00x⟩, not exactly 0. The policy runs fp32+autocast and the reference fp16, so the two are not bit-identical.
- **HH-RLHF:** best val reward accuracy ⟨a⟩, margin ⟨m⟩ at step ⟨s⟩. ⟨Trend of chosen vs rejected rewards; e.g. both decreasing, with rejected falling faster.⟩
- **UltraFeedback:** best val reward accuracy ⟨a⟩, margin ⟨m⟩ at step ⟨s⟩. ⟨…⟩
- Training loss is not used as evidence of response quality. §5 covers that.

## 5. DPO-versus-SFT Results

Judge: ⟨google/gemini-3.6-flash⟩ via `kaggle_benchmarks`. 5 pairs per request, ≥5 s sleep, ≤3 retries. Response order is randomised (seed 42), and the judge sees only "Response A/B". Unknown verdicts are counted separately and excluded from win rates.

| Comparison | Eval set | N | W | T | L | Unknown | Failed | Win rate (ties = ½) | Win rate (excl. ties) | A-position share |
|---|---|---|---|---|---|---|---|---|---|---|
| UF-DPO vs SFT | AlpacaEval 300 | ⟨⟩ | ⟨⟩ | ⟨⟩ | ⟨⟩ | ⟨⟩ | ⟨⟩ | ⟨⟩ | ⟨⟩ | ⟨⟩ |
| HH-DPO vs SFT | HH synthetic 300 | ⟨⟩ | ⟨⟩ | ⟨⟩ | ⟨⟩ | ⟨⟩ | ⟨⟩ | ⟨⟩ | ⟨⟩ | ⟨⟩ |

**HH-DPO by category:** ⟨table from `results_tables.md`⟩

**LoRA persona (reported separately):** LoRA-DPO vs SmolLM2-360M-Instruct base on 24 prompts, with the persona judge criteria (style counts only if usefulness and safety hold): ⟨W/T/L, by category⟩. ⟨Manual check: did safety prompts (grease fire, bleach + ammonia) stay correct?⟩

## 6. Interpretation and Error Analysis

- **Measured:** ⟨which model won on each set, by how much⟩.
- **Interpretation:** ⟨link to data: e.g. UltraFeedback chosen responses are longer and more structured → length/format shift; HH chosen responses favour refusals → gains concentrated in harmful categories, possible over-refusal on benign ones. Link to β, the 1e-6 LR, one epoch, and reward margins.⟩
- **Consistency across prompt types:** ⟨⟩
- **Examples:** 2–3 short excerpts: DPO better, DPO worse, little change. ⟨⟩
- **Length check:** ⟨mean output length SFT vs DPO; the judge may prefer longer answers (Dubois et al., 2024)⟩

## 7. Limitations and Reproducibility

Single seed, a single LLM judge (position and length bias; A-share reported above), 300-prompt evaluation sets, a 24-prompt persona set, short DPO training (1 epoch at 1e-6), and fp16 reference/checkpoints.

Key files: `outputs/{sft,dpo_hh,dpo_uf}/run_config.json`, `metrics.jsonl`, `outputs/lora_dpo/log_history.json`, `outputs/generations/*.json`, `outputs/eval/*_pairs.jsonl`, `*_judged.jsonl`, `*_summary.json`, `*_failures.jsonl`.

## References

1. Rafailov et al. Direct Preference Optimization: Your Language Model is Secretly a Reward Model. NeurIPS 2023.
2. Ouyang et al. Training language models to follow instructions with human feedback. NeurIPS 2022.
3. Dubois et al. Length-Controlled AlpacaEval. 2024.
4. Bai et al. Training a Helpful and Harmless Assistant with RLHF. 2022.
5. Hugging Face Transformers, TRL, and PEFT documentation.
