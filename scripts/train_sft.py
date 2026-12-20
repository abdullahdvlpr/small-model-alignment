"""From-scratch SFT loop (no HF Trainer).

fp32 master weights + fp16 autocast + GradScaler, response-only loss,
gradient accumulation, clipping, warmup+cosine, validation, best/final saves.

Example (Kaggle):
    python scripts/train_sft.py --train_path data/processed/sft_train.jsonl \
        --val_path data/processed/sft_val.jsonl --output_dir outputs/sft
"""

from __future__ import annotations

import argparse
import math
import sys
from functools import partial
from pathlib import Path

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sma.batching import build_sft_batch  # noqa: E402
from sma.data import format_prompt, read_jsonl, write_json  # noqa: E402
from sma.losses import sft_loss_from_batch  # noqa: E402
from sma.train_utils import MetricsLogger, env_report, save_checkpoint, set_seed, warmup_cosine  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--train_path", required=True)
    p.add_argument("--val_path", required=True)
    p.add_argument("--output_dir", default="outputs/sft")
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--grad_accum", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--eval_every", type=int, default=100, help="optimizer steps")
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--eval_batch_size", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing (saves memory)")
    p.add_argument("--max_train_examples", type=int, default=None, help="for quick pilots")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def collate_fn(rows, tokenizer, max_length):
    return build_sft_batch(
        tokenizer, [format_prompt(r["instruction"]) for r in rows], [r["response"] for r in rows], max_length
    )


@torch.no_grad()
def evaluate(model, loader, device, use_amp):
    torch.cuda.empty_cache()
    model.eval()
    total_nll, total_tok = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            loss, n = sft_loss_from_batch(model, batch)
        total_nll += loss.item() * n.item()
        total_tok += n.item()
    model.train()
    return total_nll / max(1, total_tok)


def main():
    args = parse_args()
    set_seed(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "run_config.json", {**vars(args), "env": env_report()})
    logger = MetricsLogger(out / "metrics.jsonl")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model_name, torch_dtype=torch.float32)
    model.config.use_cache = False
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
    model.to(args.device).train()
    use_amp = args.device.startswith("cuda")

    train_rows = read_jsonl(args.train_path)
    if args.max_train_examples:
        train_rows = train_rows[: args.max_train_examples]
    val_rows = read_jsonl(args.val_path)
    collate = partial(collate_fn, tokenizer=tokenizer, max_length=args.max_length)
    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_rows, batch_size=args.batch_size, shuffle=True, generator=g,
                              collate_fn=collate, num_workers=2)
    val_loader = DataLoader(val_rows, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate)

    # no weight decay on biases / norm weights
    decay, no_decay = [], []
    for n, prm in model.named_parameters():
        (no_decay if prm.ndim < 2 or "norm" in n.lower() else decay).append(prm)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
    )
    # leftover micro-batches (< grad_accum) at the end of an epoch are dropped
    total_steps = (len(train_loader) // args.grad_accum) * args.epochs
    warmup = max(1, int(args.warmup_ratio * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: warmup_cosine(s, total_steps, warmup))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    logger.log(event="start", n_train=len(train_rows), n_val=len(val_rows), total_steps=total_steps, warmup=warmup)

    best_val = float("inf")
    val0 = evaluate(model, val_loader, args.device, use_amp)
    logger.log(event="eval", step=0, val_loss=val0)

    step, micro, running = 0, 0, []
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(args.epochs):
        for batch in train_loader:
            batch = {k: v.to(args.device) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss, _ = sft_loss_from_batch(model, batch)
            scaler.scale(loss / args.grad_accum).backward()
            running.append(loss.item())
            micro += 1
            if micro % args.grad_accum != 0:
                continue

            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            if step % args.log_every == 0:
                logger.log(event="train", step=step, epoch=epoch, train_loss=sum(running) / len(running),
                           lr=scheduler.get_last_lr()[0], grad_norm=float(grad_norm), scale=scaler.get_scale())
                running = []
            if step % args.eval_every == 0 or step == total_steps:
                val = evaluate(model, val_loader, args.device, use_amp)
                logger.log(event="eval", step=step, val_loss=val)
                if val < best_val:
                    best_val = val
                    save_checkpoint(model, tokenizer, out / "best", extra={"step": step, "val_loss": val})
                    logger.log(event="save_best", step=step, val_loss=val)

    save_checkpoint(model, tokenizer, out / "final", extra={"step": step})
    logger.log(event="done", step=step, best_val_loss=best_val)


if __name__ == "__main__":
    main()
