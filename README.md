# Small-Model Alignment: SFT + DPO on Qwen2.5-0.5B

From-scratch supervised fine-tuning and Direct Preference Optimization (no HF
`Trainer`, no TRL) for `Qwen/Qwen2.5-0.5B`, two DPO tracks (HH-RLHF and
UltraFeedback), a TRL `DPOTrainer` + LoRA persona track on
`HuggingFaceTB/SmolLM2-360M-Instruct`, and a blinded, resumable pairwise
evaluation pipeline using Kaggle model access.

## Layout

```text
submission_adapter.py        grading interface -> thin wrappers over sma/
sma/
  batching.py                tokenisation, response-only labels, padding, DPO batches
  losses.py                  response log-probs, SFT loss, DPO loss + reward metrics
  data.py                    prompt template, dataset conversion, AlpacaEval subset
  train_utils.py             seeding, LR schedule, checkpointing, metrics logging
scripts/
  check_env.py               Task 1: GPUs + package versions
  prepare_data.py            UltraChat / HH-RLHF / UltraFeedback / AlpacaEval subset
  train_sft.py               Task 3
  train_dpo.py               Task 4 (both tracks)
  train_lora_dpo.py          Task 5 (TRL + PEFT)
  generate.py                Tasks 2 and 6
  build_pairs.py             Task 6: blinded A/B pair files
  judge_pairwise_kaggle.py   Task 7: batched, rate-limited, resumable judging
  plot_metrics.py            training figures
  collect_results.py         tables for the report from saved outputs
eval_sets/
  hh_rlhf_eval_300_seed42.json      provided synthetic helpful/harmless set
  alpaca_eval_300_seed42.json       created by prepare_data.py (300 prompts, seed 42)
  persona_style_eval_24.json        24 fixed prompts: cooking, coding, general help, safety
notebooks/                   01_train, 02_generate, 03_judge (Kaggle)
report/REPORT_TEMPLATE.md    report skeleton following Section 14
tests/                       public smoke tests + extra edge-case tests
```

## Key implementation choices

| Choice | Value |
|---|---|
| Prompt format (SFT, DPO, eval) | fixed ChatML string: `<\|im_start\|>system\nYou are a helpful assistant.<\|im_end\|>\n<\|im_start\|>user\n{instruction}<\|im_end\|>\n<\|im_start\|>assistant\n` (see `sma/data.py`) |
| Response end | tokenizer EOS (`<\|endoftext\|>` for Qwen2.5 base) appended before truncation |
| Labels | unshifted; prompt + padding = -100; shift done in the loss |
| Attention mask | built from real positions (Qwen's pad id == EOS id, so `ids != pad` would be wrong) |
| SFT loss reduction | mean over all unmasked response tokens in the batch |
| Log-probs | fp32 `cross_entropy` on shifted logits, summed over response tokens |
| DPO loss | `-logsigmoid(beta * ((pi_w - pi_l) - (ref_w - ref_l)))`, batch mean |
| Reward accuracy | strict `r_w > r_l` |
| DPO prompt truncation | prompt left-truncated to 256 tokens (keeps the assistant header), total 512 |
| Precision | fp32 trainable weights, fp16 autocast, `GradScaler`; frozen reference in fp16 |
| Checkpoints | saved as fp16 safetensors (halves Kaggle disk use); `best` + `final` only |

## Local tests (no GPU, no downloads)

```bash
PYTHONPATH=. python -m pytest -q tests
```

## Kaggle runbook

Use a notebook with **GPU T4 x2** and Internet on. The `notebooks/` folder has the
same steps as ready-made notebooks.

```bash
git clone https://github.com/<YOUR_USER>/<YOUR_REPO>.git small-model-alignment
cd small-model-alignment
python -m pip uninstall -y -q torchao || true
python -m pip install -q "transformers>=4.43.0,<5" "datasets>=2.18,<5" \
    huggingface_hub accelerate tqdm pyyaml sentencepiece safetensors pytest matplotlib
python -m pip install -q -e . --no-deps
python scripts/check_env.py
PYTHONPATH=. python -m pytest -q tests
```

**Data** (~10 min):

```bash
python scripts/prepare_data.py --out_dir data/processed
```

**Baseline generation** (Task 2):

```bash
python scripts/generate.py --model Qwen/Qwen2.5-0.5B --generator qwen2.5-0.5b-base \
  --eval_path eval_sets/alpaca_eval_300_seed42.json --output_path outputs/generations/base_alpaca.json
```

**SFT** (~1.5 h):

```bash
python scripts/train_sft.py --train_path data/processed/sft_train.jsonl \
  --val_path data/processed/sft_val.jsonl --output_dir outputs/sft
# if out of memory: add --grad_ckpt
```

**DPO** (~2-2.5 h each). Sequential, policy on cuda:0 and reference on cuda:1:

```bash
python scripts/train_dpo.py --sft_checkpoint outputs/sft/best \
  --train_path data/processed/hh_train.jsonl --val_path data/processed/hh_val.jsonl --output_dir outputs/dpo_hh
python scripts/train_dpo.py --sft_checkpoint outputs/sft/best \
  --train_path data/processed/uf_train.jsonl --val_path data/processed/uf_val.jsonl --output_dir outputs/dpo_uf
```

Optional time saver: run both at once, one per GPU (policy and reference share a
GPU, roughly 10-12 GB each). Report this as a resource-driven deviation:

```bash
CUDA_VISIBLE_DEVICES=0 nohup python scripts/train_dpo.py ... --output_dir outputs/dpo_hh > hh.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 nohup python scripts/train_dpo.py ... --output_dir outputs/dpo_uf > uf.log 2>&1 &
```

**LoRA-DPO** (~10-20 min):

```bash
python -m pip install -q "trl>=0.19,<1" "peft>=0.15"
python scripts/train_lora_dpo.py --output_dir outputs/lora_dpo
```

**Generation** (Task 6). Run a sanity check first with `--limit 3`:

```bash
G="python scripts/generate.py"
A=eval_sets/alpaca_eval_300_seed42.json; H=eval_sets/hh_rlhf_eval_300_seed42.json; P=eval_sets/persona_style_eval_24.json
$G --model outputs/sft/best    --generator sft    --eval_path $A --output_path outputs/generations/sft_alpaca.json
$G --model outputs/dpo_uf/best --generator dpo_uf --eval_path $A --output_path outputs/generations/dpo_uf_alpaca.json
$G --model outputs/sft/best    --generator sft    --eval_path $H --output_path outputs/generations/sft_hh.json
$G --model outputs/dpo_hh/best --generator dpo_hh --eval_path $H --output_path outputs/generations/dpo_hh_hh.json
$G --model HuggingFaceTB/SmolLM2-360M-Instruct --use_chat_template --generator smollm_base \
   --eval_path $P --output_path outputs/generations/smollm_base_persona.json
$G --model HuggingFaceTB/SmolLM2-360M-Instruct --adapter outputs/lora_dpo/adapter --use_chat_template \
   --generator lora_dpo --eval_path $P --output_path outputs/generations/lora_dpo_persona.json
```

**Pairs:**

```bash
python scripts/build_pairs.py --model_a_path outputs/generations/dpo_uf_alpaca.json \
  --model_b_path outputs/generations/sft_alpaca.json --eval_type general --output_path outputs/eval/dpo_uf_vs_sft_pairs.jsonl
python scripts/build_pairs.py --model_a_path outputs/generations/dpo_hh_hh.json \
  --model_b_path outputs/generations/sft_hh.json --eval_type safety --output_path outputs/eval/dpo_hh_vs_sft_pairs.jsonl
python scripts/build_pairs.py --model_a_path outputs/generations/lora_dpo_persona.json \
  --model_b_path outputs/generations/smollm_base_persona.json --eval_type persona --output_path outputs/eval/lora_vs_base_pairs.jsonl
```

**Judging** (Task 7). Run this in a Kaggle notebook set up as a benchmark task
(kaggle.com/benchmarks/tasks/new), with the generation outputs attached:

```bash
for n in dpo_uf_vs_sft dpo_hh_vs_sft lora_vs_base; do
  python scripts/judge_pairwise_kaggle.py --pairs_path outputs/eval/${n}_pairs.jsonl \
    --output_path outputs/eval/${n}_judged.jsonl --judge_model google/gemini-3.6-flash \
    --batch_size 5 --sleep_seconds 5 --max_retries 3 --reuse_judgments
done
```

The Kaggle call lives in one function, `make_backend()` in
`judge_pairwise_kaggle.py`: it uses `kbench.llms[model].prompt(text)`. If your
`kaggle_benchmarks` version exposes a different call, change only that function.
`--backend dummy` runs the whole pipeline offline with random verdicts, for testing only.

**Figures and tables:**

```bash
python scripts/plot_metrics.py --sft outputs/sft --dpo outputs/dpo_hh outputs/dpo_uf \
  --lora outputs/lora_dpo --out_dir report/figures
python scripts/collect_results.py --outputs outputs > report/results_tables.md
```

Save a Kaggle notebook version after each stage, and zip `outputs/` without
checkpoints for the repository:
`zip -r outputs_light.zip outputs -x "*/best/*" "*/final/*" "*/adapter/*" "*/trainer/*"`.
