"""
expert_system.py - System A: a knowledge-based, forward-chaining expert system.

The system has the three classic parts of a production-rule expert system
(Hayes-Roth, 1985; Jackson, 1998):

    1. Knowledge base  - IF-THEN production rules written by hand from domain
                         knowledge and the published DEX concept hierarchy
                         (Bohanec and Rajkovic, 1988).  NO class labels were
                         used to write the rules.
    2. Working memory  - the facts known about one car (inputs + derived facts).
    3. Inference engine - a match-resolve-act cycle (forward chaining) with
                         conflict resolution by salience -> specificity -> order,
                         plus refraction (a rule fires at most once).

It also provides an explanation facility (HOW was a conclusion reached) and
a verification routine that checks the knowledge base for completeness and
ambiguity over the whole attribute space without using any labels.

The rules in build_knowledge_base encode the domain assumptions stated in
Section 3.2 of the paper.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import ATTRIBUTES, CLASS_INDEX, CLASSES, decode_row


# --------------------------------------------------------------------------- #
# Rule representation
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Rule:
    """IF <conditions> THEN <attribute> = <value>.

    conditions maps an attribute to the set of values that satisfy it.
    Values inside one set are OR-ed; different attributes are AND-ed.
    """

    name: str
    conditions: dict
    conclusion: tuple
    salience: int = 0
    note: str = ""

    @property
    def specificity(self) -> int:
        return len(self.conditions)

    @property
    def n_conditions(self) -> int:
        # number of attribute tests (used for interpretability metrics)
        return len(self.conditions)

    def matches(self, wm: dict) -> bool:
        return all(attr in wm and wm[attr] in allowed for attr, allowed in self.conditions.items())

    def __str__(self) -> str:
        parts = []
        for attr, allowed in self.conditions.items():
            vals = sorted(allowed)
            parts.append(f"{attr} = {vals[0]}" if len(vals) == 1 else f"{attr} in {{{', '.join(vals)}}}")
        tag = f"  [salience {self.salience}]" if self.salience else ""
        return f"{self.name}: IF {' AND '.join(parts)} THEN {self.conclusion[0]} = {self.conclusion[1]}{tag}"


def R(name, conditions, conclusion, salience=0, note=""):
    """Small helper so the knowledge base below stays readable."""
    conds = {a: frozenset([v] if isinstance(v, str) else v) for a, v in conditions.items()}
    return Rule(name, conds, conclusion, salience, note)


VETO = 100  # salience for hard constraints ("knock-out" rules)


# --------------------------------------------------------------------------- #
# Knowledge base (written from domain knowledge, NOT from the class labels)
# --------------------------------------------------------------------------- #
def build_knowledge_base() -> list[Rule]:
    """Return the 34-rule hierarchical knowledge base.

    Concept hierarchy (Bohanec and Rajkovic, 1988):
        CAR <- PRICE (buying, maint)
            <- TECH  (COMFORT (doors, persons, lug_boot), safety)

    Domain assumptions (documented in the paper):
      A1  Purchase and maintenance costs are weighted equally (total cost of
          ownership).  PRICE: cost score 0-1 low, 2-3 medium, 4 high, 5-6 very high.
      A2  A car that carries only two people, has low safety or has a very high
          total cost is unacceptable whatever its other merits (5 veto rules).
      A3  Comfort is driven mainly by luggage space; a 2-door car carrying more
          than four people loses one comfort level (poor rear access).
      A4  TECH combines safety and comfort ordinally (both matter equally).
      A5  A very good car needs excellent technical quality at a low or medium
          price; a high price caps the evaluation at 'acceptable'; poor
          technical quality is only tolerated if the car is cheap.
    """
    kb = [
        # ---------------- Layer 1: PRICE from buying + maint (A1) ----------------
        R("P1", {"buying": "low", "maint": {"low", "med"}}, ("price", "low")),
        R("P2", {"buying": "med", "maint": "low"}, ("price", "low")),
        R("P3", {"buying": "low", "maint": {"high", "vhigh"}}, ("price", "medium")),
        R("P4", {"buying": "med", "maint": {"med", "high"}}, ("price", "medium")),
        R("P5", {"buying": "high", "maint": {"low", "med"}}, ("price", "medium")),
        R("P6", {"buying": "vhigh", "maint": "low"}, ("price", "medium")),
        R("P7", {"buying": "med", "maint": "vhigh"}, ("price", "high")),
        R("P8", {"buying": "high", "maint": "high"}, ("price", "high")),
        R("P9", {"buying": "vhigh", "maint": "med"}, ("price", "high")),
        R("P10", {"buying": "high", "maint": "vhigh"}, ("price", "very_high")),
        R("P11", {"buying": "vhigh", "maint": {"high", "vhigh"}}, ("price", "very_high")),
        # ---------------- Layer 2: COMFORT from doors, persons, lug_boot (A2, A3) --
        R("C1", {"persons": "2"}, ("comfort", "unacceptable"), VETO, "two-seater"),
        R("C2", {"persons": {"4", "more"}, "lug_boot": "big"}, ("comfort", "high")),
        R("C3", {"persons": {"4", "more"}, "lug_boot": "med"}, ("comfort", "medium")),
        R("C4", {"persons": {"4", "more"}, "lug_boot": "small"}, ("comfort", "low")),
        # Exceptions: more specific than C2-C4, so specificity makes them win.
        R("C5", {"doors": "2", "persons": "more", "lug_boot": "big"}, ("comfort", "medium"), note="exception to C2"),
        R("C6", {"doors": "2", "persons": "more", "lug_boot": "med"}, ("comfort", "low"), note="exception to C3"),
        R("C7", {"doors": "2", "persons": "more", "lug_boot": "small"}, ("comfort", "unacceptable"), note="exception to C4"),
        # ---------------- Layer 3: TECH from comfort + safety (A2, A4) -------------
        R("T1", {"safety": "low"}, ("tech", "unacceptable"), VETO, "unsafe"),
        R("T2", {"comfort": "unacceptable"}, ("tech", "unacceptable"), VETO, "uncomfortable"),
        R("T3", {"safety": "high", "comfort": "high"}, ("tech", "excellent")),
        R("T4", {"safety": "high", "comfort": "medium"}, ("tech", "good")),
        R("T5", {"safety": "med", "comfort": "high"}, ("tech", "good")),
        R("T6", {"safety": "high", "comfort": "low"}, ("tech", "acceptable")),
        R("T7", {"safety": "med", "comfort": "medium"}, ("tech", "acceptable")),
        R("T8", {"safety": "med", "comfort": "low"}, ("tech", "poor")),
        # ---------------- Layer 4: CAR from price + tech (A2, A5) ------------------
        R("K1", {"tech": "unacceptable"}, ("car", "unacc"), VETO, "technical knock-out"),
        R("K2", {"price": "very_high"}, ("car", "unacc"), VETO, "price knock-out"),
        R("K3", {"tech": "excellent", "price": {"low", "medium"}}, ("car", "vgood")),
        R("K4", {"tech": "good", "price": {"low", "medium"}}, ("car", "good")),
        R("K5", {"tech": {"good", "excellent"}, "price": "high"}, ("car", "acc")),
        R("K6", {"tech": "acceptable", "price": {"low", "medium", "high"}}, ("car", "acc")),
        R("K7", {"tech": "poor", "price": "low"}, ("car", "acc")),
        R("K8", {"tech": "poor", "price": {"medium", "high"}}, ("car", "unacc")),
    ]
    return kb


# --------------------------------------------------------------------------- #
# Inference engine
# --------------------------------------------------------------------------- #
@dataclass
class InferenceResult:
    conclusion: str
    trace: list = field(default_factory=list)  # rules in the order they fired
    working_memory: dict = field(default_factory=dict)
    used_default: bool = False
    cycles: int = 0


class ForwardChainingExpertSystem:
    """Data-driven (forward-chaining) production system."""

    def __init__(self, rules: list[Rule] | None = None, goal: str = "car", default: str = "unacc"):
        self.rules = rules if rules is not None else build_knowledge_base()
        self.goal = goal
        self.default = default
        self._order = {r.name: i for i, r in enumerate(self.rules)}

    # The expert system is not trained; fit() exists only so that the
    # experiment code can treat both systems through the same interface.
    def fit(self, X=None, y=None):
        return self

    def _priority(self, rule: Rule):
        # Conflict resolution: salience, then specificity, then textual order.
        return (rule.salience, rule.specificity, -self._order[rule.name])

    def infer(self, facts: dict) -> InferenceResult:
        wm = dict(facts)
        fired: set[str] = set()
        trace: list[Rule] = []
        cycles = 0
        while self.goal not in wm:
            cycles += 1
            # MATCH: rules whose conditions hold, that have not fired (refraction)
            # and whose conclusion is not already known (no fact is overwritten).
            conflict_set = [
                r for r in self.rules
                if r.name not in fired and r.conclusion[0] not in wm and r.matches(wm)
            ]
            if not conflict_set:
                break
            # RESOLVE
            chosen = max(conflict_set, key=self._priority)
            # ACT
            wm[chosen.conclusion[0]] = chosen.conclusion[1]
            fired.add(chosen.name)
            trace.append(chosen)
        if self.goal in wm:
            return InferenceResult(wm[self.goal], trace, wm, False, cycles)
        return InferenceResult(self.default, trace, wm, True, cycles)

    def predict(self, df: pd.DataFrame) -> list[str]:
        return [self.infer(row).conclusion for row in df[ATTRIBUTES].to_dict("records")]

    def predict_with_traces(self, df: pd.DataFrame) -> list[InferenceResult]:
        return [self.infer(row) for row in df[ATTRIBUTES].to_dict("records")]

    def predict_encoded(self, X) -> np.ndarray:
        """Predict class indices for integer-encoded rows (memoised, because the
        expert system is deterministic and the attribute space is finite)."""
        cache = self.__dict__.setdefault("_cache", {})
        out = np.empty(len(X), dtype=np.int64)
        for i, codes in enumerate(np.asarray(X)):
            key = tuple(int(c) for c in codes)
            if key not in cache:
                cache[key] = CLASS_INDEX[self.infer(decode_row(key)).conclusion]
            out[i] = cache[key]
        return out

    # ------------------------------------------------------------------ #
    # Explanation facility
    # ------------------------------------------------------------------ #
    def explain(self, facts: dict) -> str:
        res = self.infer(facts)
        lines = [f"Facts: {', '.join(f'{k}={v}' for k, v in facts.items())}"]
        for step, rule in enumerate(res.trace, 1):
            why = f" ({rule.note})" if rule.note else ""
            lines.append(f"  step {step}: {rule}{why}")
        lines.append(f"Conclusion: car = {res.conclusion}" + ("  [default]" if res.used_default else ""))
        return "\n".join(lines)

    # ------------------------------------------------------------------ #
    # Knowledge-base statistics and verification
    # ------------------------------------------------------------------ #
    def complexity(self) -> dict:
        n_cond = sum(r.n_conditions for r in self.rules)
        return {
            "n_rules": len(self.rules),
            "n_conditions": n_cond,
            "mean_rule_length": n_cond / len(self.rules),
        }

    def verify(self, space: pd.DataFrame) -> dict:
        """Check completeness, ambiguity and unused rules over every input.

        * incomplete : inputs for which no chain of rules reaches the goal.
        * ambiguous  : inputs where two top-priority rules for the same concept
                       would conclude different values.
        * unused     : rules that never fire for any possible input.
        """
        incomplete = ambiguous = 0
        fired_names: set[str] = set()
        for facts in space[ATTRIBUTES].to_dict("records"):
            res = self.infer(facts)
            incomplete += res.used_default
            fired_names.update(r.name for r in res.trace)
            wm = res.working_memory
            for concept in {r.conclusion[0] for r in self.rules}:
                candidates = [r for r in self.rules if r.conclusion[0] == concept and r.matches(wm)]
                if not candidates:
                    continue
                best = max(self._priority(r)[:2] for r in candidates)
                top_values = {r.conclusion[1] for r in candidates if self._priority(r)[:2] == best}
                if len(top_values) > 1:
                    ambiguous += 1
                    break
        unused = [r.name for r in self.rules if r.name not in fired_names]
        return {
            "inputs_checked": len(space),
            "incomplete_inputs": int(incomplete),
            "ambiguous_inputs": int(ambiguous),
            "unused_rules": unused,
        }

    def rule_listing(self) -> str:
        return "\n".join(str(r) for r in self.rules)


if __name__ == "__main__":  # quick demonstration
    es = ForwardChainingExpertSystem()
    example = {"buying": "low", "maint": "med", "doors": "4", "persons": "4",
               "lug_boot": "big", "safety": "high"}
    print(es.explain(example))
    assert set(CLASSES) >= {r.conclusion[1] for r in es.rules if r.conclusion[0] == "car"}
