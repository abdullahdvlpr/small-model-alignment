"""Download and convert all training data and the fixed AlpacaEval subset.

    python scripts/prepare_data.py --out_dir data/processed
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sma.data import prepare_alpaca_eval_subset, prepare_preferences, prepare_sft  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="data/processed")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--only", choices=["sft", "hh", "uf", "alpaca"], default=None)
    a = p.parse_args()
    stats = {}
    if a.only in (None, "sft"):
        stats["sft"] = prepare_sft(a.out_dir, 30000, 1000, a.seed)
    for track in ("hh", "uf"):
        if a.only in (None, track):
            stats[track] = prepare_preferences(track, a.out_dir, 15000, 1000, a.seed)
    if a.only in (None, "alpaca"):
        stats["alpaca_eval"] = prepare_alpaca_eval_subset("eval_sets/alpaca_eval_300_seed42.json", 300, a.seed)
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(a.out_dir) / "data_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
