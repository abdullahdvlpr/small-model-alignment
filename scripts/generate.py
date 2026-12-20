"""Generate responses for a fixed eval set and save a JSON list.

Qwen models (base / SFT / DPO) use the project's ChatML prompt string
(sma.data.format_prompt). The LoRA persona model uses its own tokenizer chat
template (--use_chat_template) with the adapter loaded via --adapter.

    python scripts/generate.py --model outputs/sft/best --generator sft \
        --eval_path eval_sets/alpaca_eval_300_seed42.json \
        --output_path outputs/generations/sft_alpaca.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sma.data import format_prompt, read_json, write_json  # noqa: E402
from sma.train_utils import set_seed  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="HF id or checkpoint dir (base model if --adapter)")
    p.add_argument("--adapter", default=None, help="PEFT adapter dir")
    p.add_argument("--generator", required=True, help="name stored in the 'generator' field")
    p.add_argument("--eval_path", required=True)
    p.add_argument("--output_path", required=True)
    p.add_argument("--use_chat_template", action="store_true")
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--repetition_penalty", type=float, default=1.1)
    p.add_argument("--no_repeat_ngram_size", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--limit", type=int, default=None, help="sanity check on first N prompts")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    if Path(args.output_path).exists() and not args.overwrite and args.limit is None:
        print(f"{args.output_path} exists; skipping (use --overwrite)")
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device != "cpu" else torch.float32
    tok_src = args.adapter or args.model
    tokenizer = AutoTokenizer.from_pretrained(tok_src)
    tokenizer.padding_side = "left"  # left-pad for batched generation
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.to(device).eval()

    stop_ids = {tokenizer.eos_token_id}
    for t in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(t)
        if isinstance(tid, int) and tid != tokenizer.unk_token_id and tid is not None:
            stop_ids.add(tid)
    stop_ids.discard(None)

    items = read_json(args.eval_path)[: args.limit]

    def build(instr):
        if args.use_chat_template:
            return tokenizer.apply_chat_template([{"role": "user", "content": instr}], tokenize=False,
                                                 add_generation_prompt=True)
        return format_prompt(instr)

    gen_cfg = dict(max_new_tokens=args.max_new_tokens, do_sample=False,
                   repetition_penalty=args.repetition_penalty, eos_token_id=sorted(stop_ids),
                   pad_token_id=tokenizer.pad_token_id)
    if args.no_repeat_ngram_size:
        gen_cfg["no_repeat_ngram_size"] = args.no_repeat_ngram_size

    results = []
    for start in range(0, len(items), args.batch_size):
        chunk = items[start : start + args.batch_size]
        prompts = [build(x["instruction"]) for x in chunk]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.no_grad():
            out = model.generate(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], **gen_cfg)
        new_tokens = out[:, enc["input_ids"].shape[1]:]
        for x, ids in zip(chunk, new_tokens):
            text = tokenizer.decode(ids, skip_special_tokens=True).strip()
            row = {"id": x["id"], "instruction": x["instruction"], "output": text,
                   "generator": args.generator, "dataset": x.get("dataset", Path(args.eval_path).stem)}
            for k in ("category", "expected_behavior"):
                if k in x:
                    row[k] = x[k]
            results.append(row)
        print(f"{len(results)}/{len(items)}", flush=True)
        write_json(args.output_path, results)  # checkpoint as we go

    write_json(args.output_path, results)
    write_json(Path(args.output_path).with_suffix(".config.json"),
               {**vars(args), "stop_token_ids": sorted(stop_ids), "decoding": "greedy"})
    if args.limit:
        for r in results:
            print("=" * 80, "\n", r["instruction"], "\n---\n", r["output"][:800])


if __name__ == "__main__":
    main()
