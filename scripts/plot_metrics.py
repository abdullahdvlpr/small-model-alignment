"""Plot SFT and DPO training curves from metrics.jsonl (and LoRA log_history.json).

    python scripts/plot_metrics.py --sft outputs/sft --dpo outputs/dpo_hh outputs/dpo_uf \
        --lora outputs/lora_dpo --out_dir report/figures
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sma.data import read_jsonl  # noqa: E402


def series(rows, event, key):
    pts = [(r["step"], r[key]) for r in rows if r.get("event") == event and key in r]
    return [p[0] for p in pts], [p[1] for p in pts]


def best_step(rows):
    s = [r["step"] for r in rows if r.get("event") == "save_best"]
    return s[-1] if s else None


def plot_sft(run_dir, out_dir):
    rows = read_jsonl(Path(run_dir) / "metrics.jsonl")
    fig, ax = plt.subplots(figsize=(6, 3.6))
    x, y = series(rows, "train", "train_loss")
    ax.plot(x, y, label="train (mean over log window)", alpha=0.8)
    x, y = series(rows, "eval", "val_loss")
    ax.plot(x, y, "o-", label="validation")
    b = best_step(rows)
    if b is not None:
        ax.axvline(b, ls="--", c="gray", label=f"best ckpt (step {b})")
    ax.set(xlabel="optimizer step", ylabel="response-token NLL", title="SFT: Qwen2.5-0.5B")
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(Path(out_dir) / "sft_loss.png", dpi=160); plt.close(fig)


def plot_dpo(run_dirs, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for run in run_dirs:
        rows = read_jsonl(Path(run) / "metrics.jsonl")
        name = Path(run).name
        for ax, tk, vk, lab in (
            (axes[0], "train_loss", "val_loss", "DPO loss"),
            (axes[1], "train_reward_accuracy", "val_reward_accuracy", "reward accuracy"),
            (axes[2], "train_reward_margin", "val_reward_margin", "reward margin"),
        ):
            x, y = series(rows, "train", tk)
            l, = ax.plot(x, y, alpha=0.45, label=f"{name} train")
            x, y = series(rows, "eval", vk)
            ax.plot(x, y, "o-", c=l.get_color(), label=f"{name} val")
            b = best_step(rows)
            if b is not None:
                ax.axvline(b, ls=":", c=l.get_color())
            ax.set(xlabel="optimizer step", ylabel=lab); ax.grid(alpha=0.3)
    axes[0].axhline(0.6931, c="gray", ls="--", lw=0.8)
    axes[0].legend(fontsize=7)
    fig.suptitle("From-scratch DPO (train = mean over 5-step window; dotted = best ckpt)")
    fig.tight_layout(); fig.savefig(Path(out_dir) / "dpo_metrics.png", dpi=160); plt.close(fig)


def plot_lora(run_dir, out_dir):
    hist = json.load(open(Path(run_dir) / "log_history.json"))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    tr = [(h["step"], h["loss"]) for h in hist if "loss" in h]
    ev = [(h["step"], h["eval_loss"]) for h in hist if "eval_loss" in h]
    acc = [(h["step"], h["rewards/accuracies"]) for h in hist if "rewards/accuracies" in h]
    if tr: ax[0].plot(*zip(*tr), label="train")
    if ev: ax[0].plot(*zip(*ev), "o-", label="val")
    ax[0].set(xlabel="step", ylabel="DPO loss", title="LoRA-DPO (SmolLM2-360M)"); ax[0].legend(); ax[0].grid(alpha=.3)
    if acc: ax[1].plot(*zip(*acc))
    ax[1].set(xlabel="step", ylabel="train reward accuracy"); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(Path(out_dir) / "lora_dpo.png", dpi=160); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sft"); p.add_argument("--dpo", nargs="*", default=[]); p.add_argument("--lora")
    p.add_argument("--out_dir", default="report/figures")
    a = p.parse_args()
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    if a.sft: plot_sft(a.sft, a.out_dir)
    if a.dpo: plot_dpo(a.dpo, a.out_dir)
    if a.lora: plot_lora(a.lora, a.out_dir)
    print(f"figures written to {a.out_dir}")


if __name__ == "__main__":
    main()
