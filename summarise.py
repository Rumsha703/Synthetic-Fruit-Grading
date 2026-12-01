"""Collect results/*.json into a Markdown table and a comparison plot.

Usage:
    python -m fruitgrade.summarise --results results
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def summarise(results_dir="results") -> Path:
    results_dir = Path(results_dir)
    rows = [json.loads(p.read_text()) for p in sorted(results_dir.glob("c*.json"))]
    if not rows:
        raise SystemExit(f"No result files found in {results_dir}")

    lines = [
        "| Config | Augment | OpenCV pre-process | In-condition acc. | Unseen-lighting acc. | Drop (pts) | Grade B recall, unseen | Grade B recall, dim |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        c, a, u = r["config"], r["in_condition"], r["unseen_lighting"]
        dim = u["by_lighting"].get("dim", {}).get("recall_by_grade", {}).get("B", float("nan"))
        lines.append(
            f"| {c['name']} | {'yes' if c['augment'] else 'no'} | {'yes' if c['preprocess'] else 'no'} "
            f"| {_pct(a['accuracy'])} | {_pct(u['accuracy'])} "
            f"| {100 * (a['accuracy'] - u['accuracy']):.1f} "
            f"| {_pct(u['recall_by_grade']['B'])} | {_pct(dim)} |")
    md = results_dir / "summary.md"
    md.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        names = [r["config"]["name"] for r in rows]
        x = list(range(len(rows)))
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar([i - 0.2 for i in x], [100 * r["in_condition"]["accuracy"] for r in rows], 0.4, label="In-condition")
        ax.bar([i + 0.2 for i in x], [100 * r["unseen_lighting"]["accuracy"] for r in rows], 0.4, label="Unseen lighting")
        ax.axhline(100 / 3, color="grey", ls="--", lw=1, label="Chance (3 grades)")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
        ax.set_ylabel("Test accuracy (%)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(results_dir / "accuracy_by_config.png", dpi=150)
    except ImportError:
        pass
    return md


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    summarise(ap.parse_args().results)
