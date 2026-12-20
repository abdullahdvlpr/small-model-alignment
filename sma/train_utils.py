"""Shared training helpers: seeding, LR schedule, checkpointing, logging."""

from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def warmup_cosine(step: int, total: int, warmup: int) -> float:
    """LR multiplier: linear warmup then cosine decay to 0."""
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def save_checkpoint(model, tokenizer, out_dir, save_dtype: str = "fp16", extra: dict | None = None) -> None:
    """Save weights (fp16 copy by default to halve Kaggle disk use) + tokenizer."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state = model.state_dict()
    if save_dtype == "fp16":
        state = {k: v.detach().to(torch.float16) if v.is_floating_point() else v for k, v in state.items()}
    model.save_pretrained(out_dir, state_dict=state, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)
    if extra:
        with open(out_dir / "checkpoint_info.json", "w") as f:
            json.dump(extra, f, indent=2)


class MetricsLogger:
    """Appends one JSON line per event so partial progress survives disconnects."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.t0 = time.time()

    def log(self, **kw) -> None:
        kw["elapsed_s"] = round(time.time() - self.t0, 1)
        with open(self.path, "a") as f:
            f.write(json.dumps(kw) + "\n")
        print(json.dumps(kw), flush=True)


def env_report() -> dict:
    import transformers

    info = {"torch": torch.__version__, "transformers": transformers.__version__,
            "cuda": torch.cuda.is_available(), "n_gpus": torch.cuda.device_count()}
    try:
        import datasets
        info["datasets"] = datasets.__version__
    except ImportError:
        pass
    info["gpus"] = [torch.cuda.get_device_name(i) for i in range(info["n_gpus"])]
    return info
