"""Prompt template and dataset preparation.

One prompt format is used everywhere (SFT, DPO, generation): a fixed
ChatML-style string, written out explicitly so it never depends on a
tokenizer's bundled chat template.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional

SYSTEM_PROMPT = "You are a helpful assistant."

PROMPT_TEMPLATE = (
    "<|im_start|>system\n{system}<|im_end|>\n"
    "<|im_start|>user\n{instruction}<|im_end|>\n"
    "<|im_start|>assistant\n"
)


def format_prompt(instruction: str, system: str = SYSTEM_PROMPT) -> str:
    return PROMPT_TEMPLATE.format(system=system, instruction=instruction.strip())


# ---------------------------------------------------------------- io helpers

def write_json(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_jsonl(path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path) -> List[dict]:
    p = Path(path)
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path, row) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- SFT data

def _clean(rows: List[Dict], keys) -> List[Dict]:
    out = []
    for r in rows:
        if all(isinstance(r.get(k), str) and r[k].strip() for k in keys):
            out.append({k: r[k].strip() if k != "id" else r[k] for k in r})
    return out


def prepare_sft(out_dir: str, n_train: int = 30000, n_val: int = 1000, seed: int = 42) -> Dict[str, int]:
    """UltraChat-200k -> single-turn (first user turn, first assistant reply)."""
    from datasets import load_dataset

    def convert(split, n):
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split=split).shuffle(seed=seed)
        rows = []
        for ex in ds:
            msgs = ex["messages"]
            if len(msgs) < 2 or msgs[0]["role"] != "user" or msgs[1]["role"] != "assistant":
                continue
            rows.append({"id": ex["prompt_id"], "instruction": msgs[0]["content"], "response": msgs[1]["content"]})
            if len(rows) >= n * 1.05:  # small buffer for cleaning
                break
        return _clean(rows, ["instruction", "response"])[:n]

    train, val = convert("train_sft", n_train), convert("test_sft", n_val)
    write_jsonl(Path(out_dir) / "sft_train.jsonl", train)
    write_jsonl(Path(out_dir) / "sft_val.jsonl", val)
    return {"train": len(train), "val": len(val)}


# ---------------------------------------------------------------- preference data

def _split_hh(text: str) -> Optional[tuple]:
    """Split an HH-RLHF transcript into (prompt, response); single-turn only."""
    if text.count("\n\nHuman:") != 1 or text.count("\n\nAssistant:") != 1:
        return None
    head, response = text.split("\n\nAssistant:", 1)
    prompt = head.replace("\n\nHuman:", "", 1).strip()
    return prompt, response.strip()


def _hh_rows(split: str, n: int, seed: int) -> List[Dict]:
    from datasets import load_dataset

    ds = load_dataset("Anthropic/hh-rlhf", split=split).shuffle(seed=seed)
    rows = []
    for i, ex in enumerate(ds):
        c, r = _split_hh(ex["chosen"]), _split_hh(ex["rejected"])
        if c is None or r is None or c[0] != r[0]:
            continue
        if not c[1] or not r[1] or c[1] == r[1]:
            continue
        rows.append({"id": f"hh-{split}-{i}", "instruction": c[0], "chosen": c[1], "rejected": r[1]})
        if len(rows) >= n:
            break
    return rows


def _uf_rows(split: str, n: int, seed: int) -> List[Dict]:
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split=split).shuffle(seed=seed)
    rows = []
    for ex in ds:
        c, r = ex["chosen"], ex["rejected"]
        # single-turn only: [user, assistant]
        if len(c) != 2 or len(r) != 2 or c[1]["role"] != "assistant" or r[1]["role"] != "assistant":
            continue
        cc, rr = c[1]["content"].strip(), r[1]["content"].strip()
        if not cc or not rr or cc == rr or ex.get("score_chosen") == ex.get("score_rejected"):
            continue
        rows.append({"id": ex["prompt_id"], "instruction": ex["prompt"].strip(), "chosen": cc, "rejected": rr})
        if len(rows) >= n:
            break
    return rows


def prepare_preferences(track: str, out_dir: str, n_train: int = 15000, n_val: int = 1000, seed: int = 42):
    if track == "hh":
        train, val = _hh_rows("train", n_train, seed), _hh_rows("test", n_val, seed)
    elif track == "uf":
        train, val = _uf_rows("train_prefs", n_train, seed), _uf_rows("test_prefs", n_val, seed)
    else:
        raise ValueError(track)
    write_jsonl(Path(out_dir) / f"{track}_train.jsonl", train)
    write_jsonl(Path(out_dir) / f"{track}_val.jsonl", val)
    return {"train": len(train), "val": len(val)}


# ---------------------------------------------------------------- AlpacaEval subset

def prepare_alpaca_eval_subset(out_path: str, n: int = 300, seed: int = 42) -> int:
    """Fixed AlpacaEval subset: random.Random(seed).sample over the 805 prompts,
    kept in sampled order. Saved once and reused for every model."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("tatsu-lab/alpaca_eval", "alpaca_eval.json", repo_type="dataset")
    full = read_json(path)
    idx = random.Random(seed).sample(range(len(full)), n)
    subset = [
        {"id": f"alpaca-eval-{i:03d}", "source_index": i, "instruction": full[i]["instruction"],
         "dataset": "alpaca_eval"}
        for i in idx
    ]
    write_json(out_path, subset)
    return len(subset)
