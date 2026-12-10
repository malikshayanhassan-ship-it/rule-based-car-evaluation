"""
hybrid.py - System C (extension): PRISM with an expert-system fallback.

Motivation (from the error analysis in the paper): almost all of PRISM's
errors occur on test cars that NO induced rule covers, which the classic
algorithm hands to a majority-class default rule.  The hybrid keeps PRISM's
decision whenever one of its rules fires and asks the knowledge-based expert
system only for the uncovered cars - i.e. the expert knowledge replaces the
uninformed default rule.  Both components remain purely rule-based.
"""

from __future__ import annotations

import numpy as np

from .expert_system import ForwardChainingExpertSystem
from .prism import PrismClassifier


class HybridPrismExpert:
    def __init__(self, expert: ForwardChainingExpertSystem | None = None):
        self.expert = expert or ForwardChainingExpertSystem()
        self.prism = PrismClassifier()

    def fit(self, X, y):
        self.prism.fit(X, y)
        return self

    def predict(self, X):
        X = np.asarray(X)
        pred = self.prism.predict(X)
        if self.prism.rules:
            covered = self.prism._match_matrix(X).any(axis=1)
        else:
            covered = np.zeros(len(X), dtype=bool)
        if (~covered).any():
            pred[~covered] = self.expert.predict_encoded(X[~covered])
        self.last_fallback_rate_ = float((~covered).mean())
        return pred

    def complexity(self):
        p, e = self.prism.complexity(), self.expert.complexity()
        n_rules = p["n_rules"] + e["n_rules"]
        n_cond = p["n_conditions"] + e["n_conditions"]
        return {"n_rules": n_rules, "n_conditions": n_cond, "mean_rule_length": n_cond / n_rules}
