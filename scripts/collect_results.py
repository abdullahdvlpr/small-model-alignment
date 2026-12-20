"""Collect real run outputs into markdown tables for the report.

Reads run_config.json / metrics.jsonl / *_summary.json written by the other
scripts and prints tables you can paste into report/REPORT_TEMPLATE.md.

    python scripts/collect_results.py --outputs outputs > report/results_tables.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sma.data import read_jsonl  # noqa: E402


def load(p):
    p = Path(p)
    return json.load(open(p)) if p.exists() else None


def last_eval(run):
    ev = [r for r in read_jsonl(Path(run) / "metrics.jsonl") if r.get("event") == "eval"]
    return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="outputs")
    a = ap.parse_args()
    o = Path(a.outputs)

    print("## Training summary\n")
    sft = load(o / "sft/run_config.json")
    if sft:
        ev = last_eval(o / "sft")
        best = load(o / "sft/best/checkpoint_info.json") or {}
        print(f"- SFT: initial val loss {ev[0]['val_loss']:.4f}, best val loss {best.get('val_loss', float('nan')):.4f} "
              f"at step {best.get('step')}, final step {ev[-1]['step']}\n")
    for run in ("dpo_hh", "dpo_uf"):
        if (o / run / "metrics.jsonl").exists():
            ev = last_eval(o / run)
            best = load(o / run / "best/checkpoint_info.json") or {}
            print(f"- {run}: step0 val acc {ev[0]['val_reward_accuracy']:.3f}; best val reward acc "
                  f"{best.get('val_reward_accuracy', float('nan')):.3f} (margin {best.get('val_reward_margin', float('nan')):.3f}, "
                  f"loss {best.get('val_loss', float('nan')):.4f}) at step {best.get('step')}; final-eval acc "
                  f"{ev[-1]['val_reward_accuracy']:.3f}\n")
    lora = load(o / "lora_dpo/run_config.json")
    if lora:
        fe = lora.get("final_eval", {})
        print(f"- LoRA-DPO: trainable {lora['trainable_params']:,} / {lora['total_params']:,} params; "
              f"val loss {fe.get('eval_loss', float('nan')):.4f}, val reward acc {fe.get('eval_rewards/accuracies', float('nan')):.3f}, "
              f"margin {fe.get('eval_rewards/margins', float('nan')):.3f}\n")

    print("\n## Pairwise results (candidate vs baseline)\n")
    print("| Comparison | Judge | N | Wins | Ties | Losses | Unknown | Failures | Win rate (ties=0.5) | Win rate (excl. ties) | A-position share |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for s in sorted((o / "eval").glob("*_summary.json")):
        d = load(s)
        print(f"| {s.stem.removesuffix('_summary').removesuffix('_judged')} | {d['judge_model']} | {d['n_pairs_total']} | {d['win']} | {d['tie']} | "
              f"{d['loss']} | {d['unknown']} | {d['failures']} | {d['win_rate_ties_half']:.3f} | "
              f"{d['win_rate_excl_ties']:.3f} | {d['position_bias_A_share']:.3f} |")
    for s in sorted((o / "eval").glob("*_summary.json")):
        d = load(s)
        if len(d.get("by_category", {})) > 1:
            print(f"\n### {s.stem} by category\n\n| Category | W | T | L | U |\n|---|---|---|---|---|")
            for c, v in sorted(d["by_category"].items()):
                print(f"| {c} | {v['win']} | {v['tie']} | {v['loss']} | {v['unknown']} |")


if __name__ == "__main__":
    main()
