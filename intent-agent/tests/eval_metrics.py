"""
Precision evaluation script for intent detection.

Runs each entry in tests/dataset.json through the live app and reports
per-sample and aggregate metrics: exact match, precision, recall, F1.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from intent_agent.graph import app
from intent_agent.state import AgentState

DATASET_PATH = Path(__file__).parent / "dataset.json"


def _precision(predicted: list[str], expected: list[str]) -> float:
    if not predicted:
        return 0.0
    return len(set(predicted) & set(expected)) / len(set(predicted))


def _recall(predicted: list[str], expected: list[str]) -> float:
    if not expected:
        return 1.0
    return len(set(predicted) & set(expected)) / len(set(expected))


def _f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if (p + r) else 0.0


def evaluate() -> None:
    cases = json.loads(DATASET_PATH.read_text())

    rows: list[dict] = []
    for case in cases:
        query = case["input"]["user_query"]
        expected_intents: list[str] = case["expected"]["detected_intents"]

        result = app.invoke(AgentState(user_query=query))
        predicted: list[str] = result["detected_intents"]

        p = _precision(predicted, expected_intents)
        r = _recall(predicted, expected_intents)
        f = _f1(p, r)
        exact = set(predicted) == set(expected_intents)

        rows.append(
            {
                "id": case["id"],
                "expected": expected_intents,
                "predicted": predicted,
                "exact": exact,
                "precision": p,
                "recall": r,
                "f1": f,
            }
        )

    # ── per-sample table ──────────────────────────────────────────────────────
    col_w = 28
    print(f"\n{'ID':<{col_w}} {'Expected':<20} {'Predicted':<20} {'EM':>4} {'P':>6} {'R':>6} {'F1':>6}")
    print("-" * (col_w + 20 + 20 + 4 + 6 + 6 + 6 + 6))
    for r in rows:
        em = "yes" if r["exact"] else "no"
        print(
            f"{r['id']:<{col_w}} "
            f"{str(r['expected']):<20} "
            f"{str(r['predicted']):<20} "
            f"{em:>4} "
            f"{r['precision']:>6.2f} "
            f"{r['recall']:>6.2f} "
            f"{r['f1']:>6.2f}"
        )

    # ── aggregate ────────────────────────────────────────────────────────────
    n = len(rows)
    avg_p = sum(r["precision"] for r in rows) / n
    avg_r = sum(r["recall"] for r in rows) / n
    avg_f1 = sum(r["f1"] for r in rows) / n
    exact_rate = sum(r["exact"] for r in rows) / n

    print()
    print(f"Samples      : {n}")
    print(f"Exact match  : {exact_rate:.2%}  ({sum(r['exact'] for r in rows)}/{n})")
    print(f"Macro precision: {avg_p:.4f}")
    print(f"Macro recall   : {avg_r:.4f}")
    print(f"Macro F1       : {avg_f1:.4f}")


if __name__ == "__main__":
    evaluate()
