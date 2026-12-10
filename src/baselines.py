"""
baselines.py - Two reference rule-based classifiers.

* ZeroR : a single default rule that always predicts the majority class.
* OneR  : Holte's (1993) 1-Rule - one rule per value of the single attribute
          whose rules make the fewest training errors.

They give a floor against which Systems A and B are judged.
"""

from __future__ import annotations

import numpy as np

from .data import ATTRIBUTES, CLASSES, DOMAINS


class ZeroR:
    def fit(self, X, y):
        self.label_ = int(np.bincount(y, minlength=len(CLASSES)).argmax())
        return self

    def predict(self, X):
        return np.full(len(X), self.label_, dtype=np.int64)

    def complexity(self):
        return {"n_rules": 1, "n_conditions": 0, "mean_rule_length": 0.0}


class OneR:
    def fit(self, X, y):
        self.default_ = int(np.bincount(y, minlength=len(CLASSES)).argmax())
        best = None
        for a, attr in enumerate(ATTRIBUTES):
            table, errors = {}, 0
            for v in range(len(DOMAINS[attr])):
                m = X[:, a] == v
                if not m.any():
                    table[v] = self.default_
                    continue
                counts = np.bincount(y[m], minlength=len(CLASSES))
                table[v] = int(counts.argmax())
                errors += int(m.sum() - counts.max())
            if best is None or errors < best[0]:
                best = (errors, a, table)
        _, self.attr_, self.table_ = best
        return self

    def predict(self, X):
        return np.array([self.table_.get(int(v), self.default_) for v in X[:, self.attr_]], dtype=np.int64)

    def complexity(self):
        return {"n_rules": len(self.table_), "n_conditions": len(self.table_), "mean_rule_length": 1.0}

    def rule_listing(self):
        attr = ATTRIBUTES[self.attr_]
        return "\n".join(f"IF {attr} = {DOMAINS[attr][v]} THEN class = {CLASSES[c]}" for v, c in self.table_.items())
