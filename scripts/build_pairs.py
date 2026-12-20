"""Build blinded pairwise files: DPO vs SFT on identical prompts.

Response order is randomised per pair (seeded); the A/B -> model mapping is
kept in hidden metadata that the judge never sees.

    python scripts/build_pairs.py --model_a_path outputs/generations/dpo_uf_alpaca.json \
        --model_b_path outputs/generations/sft_alpaca.json \
        --output_path outputs/eval/dpo_uf_vs_sft_pairs.jsonl
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sma.data import read_json, write_jsonl  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_a_path", required=True, help="candidate (e.g. DPO) generations")
    p.add_argument("--model_b_path", required=True, help="baseline (e.g. SFT) generations")
    p.add_argument("--output_path", required=True)
    p.add_argument("--eval_type", choices=["general", "safety", "persona"], default="general")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    cand = {r["id"]: r for r in read_json(a.model_a_path)}
    base = {r["id"]: r for r in read_json(a.model_b_path)}
    ids = [i for i in base if i in cand]  # baseline order
    missing = set(base) ^ set(cand)
    if missing:
        print(f"[warn] {len(missing)} ids not present in both files; skipped")

    rng = random.Random(a.seed)
    rows = []
    for i in ids:
        c, b = cand[i], base[i]
        assert c["instruction"] == b["instruction"], f"prompt mismatch for {i}"
        swap = rng.random() < 0.5
        first, second = (b, c) if swap else (c, b)
        rows.append({
            "pair_id": i,
            "instruction": c["instruction"],
            "eval_type": a.eval_type,
            "category": c.get("category"),
            "response_a": first["output"],
            "response_b": second["output"],
            "_hidden": {"A": first["generator"], "B": second["generator"],
                        "candidate": c["generator"], "baseline": b["generator"]},
        })
    write_jsonl(a.output_path, rows)
    print(f"wrote {len(rows)} pairs -> {a.output_path}")


if __name__ == "__main__":
    main()
