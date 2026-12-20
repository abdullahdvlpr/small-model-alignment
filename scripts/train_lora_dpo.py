"""Task 5: TRL DPOTrainer + PEFT/LoRA persona tuning on SmolLM2-360M-Instruct.

LoRA choices (justify in report):
* r=16, alpha=32, dropout=0.05: enough capacity for a *style* shift on ~200
  pairs without being able to memorise much content.
* target modules: all attention (q,k,v,o) and MLP (gate,up,down) projections;
  style lives in both, and the model is small so the adapter stays ~1-2% of params.
* lr 5e-5 (LoRA tolerates higher LR than full fine-tuning), 3 epochs,
  batch 4 x accum 2 = 8. beta 0.1 as in the from-scratch runs.

    python scripts/train_lora_dpo.py --output_dir outputs/lora_dpo
"""

from __future__ import annotations

import argparse
import inspect
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sma.data import read_json, write_json  # noqa: E402
from sma.train_utils import env_report, set_seed  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", default="HuggingFaceTB/SmolLM2-360M-Instruct")
    p.add_argument("--data_path", default="data/persona_lora/ramsay_style_preferences.json")
    p.add_argument("--output_dir", default="outputs/lora_dpo")
    p.add_argument("--r", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--val_fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def to_conversational(row):
    return {
        "prompt": [{"role": "user", "content": row["prompt"]}],
        "chosen": [{"role": "assistant", "content": row["chosen"]}],
        "rejected": [{"role": "assistant", "content": row["rejected"]}],
    }


def filtered_kwargs(cls, **kw):
    """Keep only kwargs this TRL version accepts (TRL renames args across releases)."""
    names = set(inspect.signature(cls.__init__).parameters)
    dropped = sorted(k for k in kw if k not in names)
    if dropped:
        print(f"[info] {cls.__name__} does not accept {dropped}; skipping them")
    return {k: v for k, v in kw.items() if k in names}


def main():
    args = parse_args()
    set_seed(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer
    import peft
    import trl

    rows = read_json(args.data_path)
    rng = random.Random(args.seed)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    n_val = max(1, int(len(rows) * args.val_fraction))
    val_rows = [to_conversational(rows[i]) for i in idx[:n_val]]
    train_rows = [to_conversational(rows[i]) for i in idx[n_val:]]
    train_ds, val_ds = Dataset.from_list(train_rows), Dataset.from_list(val_rows)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model_name, torch_dtype=torch.float32)

    lora = LoraConfig(
        r=args.r, lora_alpha=args.alpha, lora_dropout=args.dropout, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    cfg = DPOConfig(**filtered_kwargs(
        DPOConfig,
        output_dir=str(out / "trainer"),
        beta=args.beta,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        max_length=args.max_length,
        max_prompt_length=256,
        logging_steps=2,
        eval_strategy="epoch",
        save_strategy="no",
        fp16=torch.cuda.is_available(),
        bf16=False,  # T4 has no bf16; newer TRL defaults bf16=True
        use_cpu=not torch.cuda.is_available(),
        report_to="none",
        seed=args.seed,
        remove_unused_columns=False,
    ))
    trainer_kw = dict(model=model, args=cfg, train_dataset=train_ds, eval_dataset=val_ds, peft_config=lora)
    sig = inspect.signature(DPOTrainer.__init__).parameters
    trainer_kw["processing_class" if "processing_class" in sig else "tokenizer"] = tokenizer
    trainer = DPOTrainer(**trainer_kw)
    trainer.model.print_trainable_parameters()

    trainer.train()
    eval_metrics = trainer.evaluate()

    trainer.model.save_pretrained(out / "adapter")
    tokenizer.save_pretrained(out / "adapter")
    with open(out / "log_history.json", "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)
    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in trainer.model.parameters())
    write_json(out / "run_config.json", {
        **vars(args), "n_train": len(train_rows), "n_val": len(val_rows),
        "trainable_params": trainable, "total_params": total,
        "final_eval": eval_metrics, "trl": trl.__version__, "peft": peft.__version__, "env": env_report(),
    })
    print(json.dumps(eval_metrics, indent=2))


if __name__ == "__main__":
    main()
