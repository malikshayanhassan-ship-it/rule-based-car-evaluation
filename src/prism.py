"""
prism.py - System B: the PRISM rule-induction algorithm (Cendrowska, 1987).

PRISM is a "separate-and-conquer" (sequential covering) learner
(Fuernkranz, 1999).  For every class in turn it:

    1. starts from the full training set E;
    2. grows one rule by repeatedly adding the attribute-value test that
       maximises p(class | test) on the instances still covered
       (ties -> the test covering more instances of the class);
    3. stops growing when the rule is perfect (covers only that class);
    4. removes the covered instances from E and repeats while E still
       contains instances of the class.

Design decisions taken in this implementation (explained in the paper):
    * Clash handling (as described for Prism by Bramer, 2016): if all attributes are used and the
      rule is still impure (only possible with noisy labels) the rule is kept
      when the target class is the majority of what it covers, otherwise it is
      discarded and the covered target instances are set aside.
    * Conflict resolution at prediction time: PRISM produces an UNORDERED rule
      set, so a test instance may match rules for different classes.  The rule
      with the highest Laplace accuracy (p+1)/(n+k) on the training set wins;
      ties go to the rule with the larger coverage.
    * Instances matched by no rule receive the training majority class
      (default rule).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import ATTRIBUTES, CLASSES, DOMAINS


@dataclass
class PrismRule:
    conditions: list            # list of (attribute index, value index)
    label: int                  # predicted class index
    cover: int = 0              # training instances covered
    correct: int = 0            # ... of which belong to `label`
    laplace: float = 0.0

    def covers(self, X: np.ndarray) -> np.ndarray:
        mask = np.ones(len(X), dtype=bool)
        for a, v in self.conditions:
            mask &= X[:, a] == v
        return mask

    def __str__(self) -> str:
        conds = " AND ".join(f"{ATTRIBUTES[a]} = {DOMAINS[ATTRIBUTES[a]][v]}" for a, v in self.conditions)
        return (f"IF {conds or 'TRUE'} THEN class = {CLASSES[self.label]}"
                f"   (covers {self.cover}, correct {self.correct}, Laplace {self.laplace:.3f})")


class PrismClassifier:
    def __init__(self, n_values=None, n_classes: int = len(CLASSES)):
        self.n_values = n_values or [len(DOMAINS[a]) for a in ATTRIBUTES]
        self.n_classes = n_classes
        self.rules: list[PrismRule] = []
        self.default_: int = 0
        self.n_clashes_ = 0

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    def _grow_rule(self, X, y, E, c):
        """Grow one rule for class c on the instances flagged in E."""
        covered = E.copy()
        conditions, used = [], set()
        n_attr = X.shape[1]
        while True:
            yc = y[covered]
            if (yc == c).all():                      # perfect rule
                break
            if len(used) == n_attr:                  # clash: nothing left to add
                break
            best_key, best = None, None
            pos_mask = yc == c
            for a in range(n_attr):
                if a in used:
                    continue
                vals = X[covered, a]
                tot = np.bincount(vals, minlength=self.n_values[a])
                pos = np.bincount(vals[pos_mask], minlength=self.n_values[a])
                for v in range(self.n_values[a]):
                    if tot[v] == 0:
                        continue
                    key = (pos[v] / tot[v], pos[v])  # max p(c|test), then max coverage
                    if best_key is None or key > best_key:
                        best_key, best = key, (a, v)
            a, v = best
            conditions.append((a, v))
            used.add(a)
            covered &= X[:, a] == v
        return conditions, covered

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X)
        y = np.asarray(y)
        self.default_ = int(np.bincount(y, minlength=self.n_classes).argmax())
        self.rules, self.n_clashes_ = [], 0
        for c in range(self.n_classes):
            E = np.ones(len(y), dtype=bool)          # reset for every class
            while (E & (y == c)).any():
                conditions, covered = self._grow_rule(X, y, E, c)
                counts = np.bincount(y[covered], minlength=self.n_classes)
                if counts[c] == counts.sum():        # perfect rule
                    self.rules.append(PrismRule(conditions, c))
                    E &= ~covered
                else:                                # clash (noisy data only)
                    self.n_clashes_ += 1
                    if counts[c] >= counts.max():    # target class is the majority
                        self.rules.append(PrismRule(conditions, c))
                        E &= ~covered
                    else:                            # discard, set positives aside
                        E &= ~(covered & (y == c))
        # Rule quality on the whole training set, used for conflict resolution.
        for r in self.rules:
            m = r.covers(X)
            r.cover = int(m.sum())
            r.correct = int((y[m] == r.label).sum())
            r.laplace = (r.correct + 1) / (r.cover + self.n_classes)
        # Priority order: Laplace desc, coverage desc, induction order asc.
        keys = [(-r.laplace, -r.cover, i) for i, r in enumerate(self.rules)]
        self._priority = [i for _, _, i in sorted(keys)]
        return self

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #
    def _match_matrix(self, X):
        return np.column_stack([r.covers(X) for r in self.rules]) if self.rules else np.zeros((len(X), 0), bool)

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        pred = np.full(len(X), self.default_, dtype=np.int64)
        if not self.rules:
            return pred
        M = self._match_matrix(X)[:, self._priority]      # columns in priority order
        any_match = M.any(axis=1)
        first = M.argmax(axis=1)                           # first matching = best rule
        labels = np.array([self.rules[i].label for i in self._priority])
        pred[any_match] = labels[first[any_match]]
        return pred

    def diagnostics(self, X: np.ndarray) -> dict:
        """Coverage and conflict statistics on a set of instances."""
        M = self._match_matrix(np.asarray(X))
        labels = np.array([r.label for r in self.rules])
        n_match = M.sum(axis=1)
        conflicts = sum(len(set(labels[row])) > 1 for row in M)
        return {
            "coverage": float((n_match > 0).mean()),
            "conflict_rate": conflicts / len(M),
            "mean_rules_matched": float(n_match.mean()),
        }

    def complexity(self) -> dict:
        n_cond = sum(len(r.conditions) for r in self.rules)
        return {
            "n_rules": len(self.rules),
            "n_conditions": n_cond,
            "mean_rule_length": n_cond / max(len(self.rules), 1),
        }

    def rule_listing(self) -> str:
        return "\n".join(f"R{i + 1}: {r}" for i, r in enumerate(self.rules))
