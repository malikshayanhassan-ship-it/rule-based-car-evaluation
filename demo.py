"""
demo.py - Classify individual cars with all three rule-based systems and show
WHY each decision was made.

    python demo.py                       # runs the sample cars in data/sample_cars.csv
    python demo.py --buying low --maint med --doors 4 --persons 4 --lug_boot big --safety high
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import ATTRIBUTES, CLASSES, DOMAINS, encode, load_car_data
from src.expert_system import ForwardChainingExpertSystem
from src.hybrid import HybridPrismExpert
from src.prism import PrismClassifier

SAMPLE = Path(__file__).resolve().parent / "data" / "sample_cars.csv"


def describe(facts: dict, es, prism, hybrid) -> str:
    row = pd.DataFrame([facts])
    row["class"] = "unacc"  # placeholder so encode() can be reused
    X, _ = encode(row)
    out = ["=" * 78, es.explain(facts)]
    matched = [r for r in prism.rules if r.covers(X)[0]]
    if matched:
        best = max(matched, key=lambda r: (r.laplace, r.cover))
        out.append(f"PRISM: {len(matched)} rule(s) fire; winning rule -> {best}")
    else:
        out.append(f"PRISM: no rule fires -> default class '{CLASSES[prism.default_]}'")
    out.append(f"Hybrid decision: {CLASSES[hybrid.predict(X)[0]]}")
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ATTRIBUTES:
        parser.add_argument(f"--{a}", choices=DOMAINS[a])
    args = parser.parse_args()

    df = load_car_data()
    X, y = encode(df)
    es = ForwardChainingExpertSystem()
    # Learners are trained on 90 % of the data so the demo cars can be unseen.
    rng = np.random.default_rng(0)
    train = rng.permutation(len(y))[: int(0.9 * len(y))]
    prism = PrismClassifier().fit(X[train], y[train])
    hybrid = HybridPrismExpert(es).fit(X[train], y[train])

    given = {a: getattr(args, a) for a in ATTRIBUTES}
    if all(v is not None for v in given.values()):
        cars = [given]
    else:
        cars = pd.read_csv(SAMPLE, dtype=str)[ATTRIBUTES].to_dict("records")
    for facts in cars:
        print(describe(facts, es, prism, hybrid))


if __name__ == "__main__":
    main()
