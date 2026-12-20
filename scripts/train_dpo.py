"""From-scratch DPO loop (no TRL). Same code for the HH-RLHF and UltraFeedback runs.

Policy: SFT best checkpoint, trainable, fp32 weights + fp16 autocast, on cuda:0.
Reference: frozen copy of the same checkpoint, fp16, on cuda:1 (cuda:0 if only one GPU).
Best checkpoint is chosen by validation reward accuracy.

Example:
    python scripts/train_dpo.py --sft_checkpoint outputs/sft/best \
        --train_path data/processed/hh_train.jsonl --val_path data/processed/hh_val.jsonl \
        --output_dir outputs/dpo_hh
"""

from __future__ import annotations

import argparse
import sys
from functools import partial
from pathlib import Path

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sma.batching import build_dpo_batch  # noqa: E402
from sma.data import format_prompt, read_jsonl, write_json  # noqa: E402
from sma.losses import dpo_forward  # noqa: E402
from sma.train_utils import MetricsLogger, env_report, save_checkpoint, set_seed  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--sft_checkpoint", required=True)
    p.add_argument("--train_path", required=True)
    p.add_argument("--val_path", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--warmup_steps", type=int, default=0, help="0 = fixed LR (guide recipe)")
    p.add_argument("--optimizer", choices=["rmsprop", "adamw"], default="rmsprop")
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--max_prompt_length", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=32)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--eval_every", type=int, default=100, help="optimizer steps")
    p.add_argument("--log_every", type=int, default=5)
    p.add_argument("--eval_batch_size", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--grad_ckpt", action="store_true")
    p.add_argument("--max_train_examples", type=int, default=None)
    p.add_argument("--max_val_examples", type=int, default=None)
    return p.parse_args()


def collate_fn(rows, tokenizer, max_length, max_prompt_length):
    return build_dpo_batch(
        tokenizer,
        [format_prompt(r["instruction"]) for r in rows],
        [r["chosen"] for r in rows],
        [r["rejected"] for r in rows],
        max_length,
        max_prompt_length=max_prompt_length,
    )


@torch.no_grad()
def evaluate(policy, reference, loader, beta, pad_id, use_amp):
    torch.cuda.empty_cache()
    policy.eval()
    sums = {"loss": 0.0, "reward_accuracy": 0.0, "reward_margin": 0.0, "chosen_reward": 0.0, "rejected_reward": 0.0}
    n = 0
    for batch in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = dpo_forward(policy, reference, batch, beta, concatenated=True, pad_id=pad_id)
        k = out["losses"].numel()
        sums["loss"] += out["losses"].sum().item()
        cr, rr = out["chosen_rewards"], out["rejected_rewards"]
        sums["reward_accuracy"] += (cr > rr).float().sum().item()
        sums["reward_margin"] += (cr - rr).sum().item()
        sums["chosen_reward"] += cr.sum().item()
        sums["rejected_reward"] += rr.sum().item()
        n += k
    policy.train()
    return {f"val_{k}": v / max(1, n) for k, v in sums.items()}


def main():
    args = parse_args()
    set_seed(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "run_config.json", {**vars(args), "env": env_report()})
    logger = MetricsLogger(out / "metrics.jsonl")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    n_gpu = torch.cuda.device_count()
    use_amp = n_gpu > 0
    pol_dev = "cuda:0" if n_gpu else "cpu"
    ref_dev = "cuda:1" if n_gpu > 1 else pol_dev

    tokenizer = AutoTokenizer.from_pretrained(args.sft_checkpoint)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id

    policy = AutoModelForCausalLM.from_pretrained(args.sft_checkpoint, torch_dtype=torch.float32).to(pol_dev)
    policy.config.use_cache = False
    if args.grad_ckpt:
        policy.gradient_checkpointing_enable()
    policy.train()

    reference = AutoModelForCausalLM.from_pretrained(
        args.sft_checkpoint, torch_dtype=torch.float16 if use_amp else torch.float32
    ).to(ref_dev)
    reference.eval()
    reference.requires_grad_(False)

    train_rows = read_jsonl(args.train_path)[: args.max_train_examples]
    val_rows = read_jsonl(args.val_path)[: args.max_val_examples]
    collate = partial(collate_fn, tokenizer=tokenizer, max_length=args.max_length,
                      max_prompt_length=args.max_prompt_length)
    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_rows, batch_size=args.batch_size, shuffle=True, generator=g,
                              collate_fn=collate, num_workers=2)
    val_loader = DataLoader(val_rows, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate)

    params = [p for p in policy.parameters() if p.requires_grad]
    if args.optimizer == "rmsprop":
        optimizer = torch.optim.RMSprop(params, lr=args.lr)
    else:
        optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / args.warmup_steps) if args.warmup_steps > 0 else 1.0
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    total_steps = (len(train_loader) // args.grad_accum) * args.epochs
    logger.log(event="start", n_train=len(train_rows), n_val=len(val_rows), total_steps=total_steps,
               policy_device=pol_dev, reference_device=ref_dev)

    # Step-0 eval: with identical weights rewards are ~0. Because the policy runs
    # fp32+autocast and the reference fp16, they are not bit-identical, so the
    # strict-'>' accuracy may be slightly above 0 rather than exactly 0.
    metrics = evaluate(policy, reference, val_loader, args.beta, pad_id, use_amp)
    logger.log(event="eval", step=0, **metrics)
    best_acc = -1.0

    step, micro = 0, 0
    acc = {"loss": [], "acc": [], "margin": [], "chosen": [], "rejected": []}
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(args.epochs):
        for batch in train_loader:
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                outd = dpo_forward(policy, reference, batch, args.beta, concatenated=True, pad_id=pad_id)
            scaler.scale(outd["loss"] / args.grad_accum).backward()
            acc["loss"].append(outd["loss"].item())
            acc["acc"].append(outd["reward_accuracy"].item())
            acc["margin"].append(outd["reward_margin"].item())
            acc["chosen"].append(outd["chosen_rewards"].mean().item())
            acc["rejected"].append(outd["rejected_rewards"].mean().item())
            micro += 1
            if micro % args.grad_accum != 0:
                continue

            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            if step % args.log_every == 0:
                logger.log(event="train", step=step, epoch=epoch,
                           train_loss=sum(acc["loss"]) / len(acc["loss"]),
                           train_reward_accuracy=sum(acc["acc"]) / len(acc["acc"]),
                           train_reward_margin=sum(acc["margin"]) / len(acc["margin"]),
                           train_chosen_reward=sum(acc["chosen"]) / len(acc["chosen"]),
                           train_rejected_reward=sum(acc["rejected"]) / len(acc["rejected"]),
                           grad_norm=float(grad_norm), lr=scheduler.get_last_lr()[0])
                acc = {k: [] for k in acc}
            if step % args.eval_every == 0 or step == total_steps:
                metrics = evaluate(policy, reference, val_loader, args.beta, pad_id, use_amp)
                logger.log(event="eval", step=step, **metrics)
                if metrics["val_reward_accuracy"] > best_acc:
                    best_acc = metrics["val_reward_accuracy"]
                    save_checkpoint(policy, tokenizer, out / "best",
                                    extra={"step": step, **metrics, "reference": args.sft_checkpoint})
                    logger.log(event="save_best", step=step, val_reward_accuracy=best_acc)

    save_checkpoint(policy, tokenizer, out / "final", extra={"step": step, "reference": args.sft_checkpoint})
    logger.log(event="done", step=step, best_val_reward_accuracy=best_acc)


if __name__ == "__main__":
    main()
