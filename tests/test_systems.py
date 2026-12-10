"""
Unit tests for the rule-based systems.  Run with either:

    python -m tests.test_systems
    python -m pytest tests
"""

import numpy as np

from src.data import CLASSES, attribute_space, encode, load_car_data
from src.expert_system import ForwardChainingExpertSystem
from src.metrics import confusion, kappa, summary
from src.prism import PrismClassifier


def test_knowledge_base_is_complete_and_unambiguous():
    report = ForwardChainingExpertSystem().verify(attribute_space())
    assert report["inputs_checked"] == 1728
    assert report["incomplete_inputs"] == 0
    assert report["ambiguous_inputs"] == 0
    assert report["unused_rules"] == []


def test_veto_rules_win_conflict_resolution():
    es = ForwardChainingExpertSystem()
    best_car = {"buying": "low", "maint": "low", "doors": "4", "persons": "more",
                "lug_boot": "big", "safety": "high"}
    assert es.infer(best_car).conclusion == "vgood"
    assert es.infer({**best_car, "safety": "low"}).conclusion == "unacc"
    assert es.infer({**best_car, "persons": "2"}).conclusion == "unacc"


def test_specific_exception_overrides_general_rule():
    es = ForwardChainingExpertSystem()
    facts = {"buying": "low", "maint": "low", "doors": "2", "persons": "more",
             "lug_boot": "big", "safety": "high"}
    res = es.infer(facts)
    assert "C5" in [r.name for r in res.trace] and "C2" not in [r.name for r in res.trace]


def test_prism_toy_example():
    # Two attributes; class 1 iff attribute 0 == 1 (a perfectly learnable concept).
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [1, 2], [0, 2]])
    y = np.array([0, 0, 1, 1, 1, 0])
    p = PrismClassifier(n_values=[2, 3], n_classes=2).fit(X, y)
    assert (p.predict(X) == y).all()
    assert p.complexity()["n_rules"] == 2          # one rule per class
    assert all(len(r.conditions) == 1 for r in p.rules)


def test_prism_fits_noise_free_car_data_perfectly():
    X, y = encode(load_car_data())
    p = PrismClassifier().fit(X, y)
    assert (p.predict(X) == y).all()


def test_metrics_against_hand_calculation():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    cm = confusion(y_true, y_pred, k=2)
    assert cm.tolist() == [[1, 1], [0, 2]]
    assert abs(kappa(cm) - 0.5) < 1e-12               # po = .75, pe = .5
    s = summary(np.array([0, 3]), np.array([0, 1]))
    assert s["ordinal_mae"] == 1.0 and s["severe_error_rate"] == 0.5


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print(f"{len(tests)} tests passed; classes = {CLASSES}")
