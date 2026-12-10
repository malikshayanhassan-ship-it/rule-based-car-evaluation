"""
run_experiments.py - Reproduces every number, table and figure in the paper.

    python run_experiments.py            # full run (about 4 minutes)

Experiments
    E1  Main comparison : 10 x stratified 10-fold cross-validation
    E2  Data efficiency : learning curves, 1 % - 90 % of the data, 30 repeats
    E3  Robustness      : 0 - 40 % random label noise in the TRAINING folds only
    E4  Knowledge-base analysis : verification, rule-level error attribution,
                                  explanation traces, induced rule listings

Outputs are written to results/ (CSV, JSON, TXT) and figures/ (PNG, 300 dpi).

The experimental design (protocols, metrics, statistical tests) is described
and justified in the paper, Sections 3.6-3.7.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from src.baselines import OneR, ZeroR
from src.data import CLASSES, attribute_space, encode, load_car_data
from src.expert_system import ForwardChainingExpertSystem
from src.figures import (plot_architecture, plot_confusions, plot_learning_curve,
                         plot_noise, plot_per_class_f1)
from src.hybrid import HybridPrismExpert
from src.metrics import (confusion, corrected_resampled_ttest, mcnemar,
                         stratified_kfold, stratified_sample, summary)
from src.prism import PrismClassifier

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
SEED = 42
N_REPEATS, N_FOLDS = 10, 10


class ExpertAdapter:
    """Gives the expert system the same fit/predict interface as the learners."""

    def __init__(self, es):
        self.es = es

    def fit(self, X, y):
        return self  # knowledge-based: nothing is learned from data

    def predict(self, X):
        return self.es.predict_encoded(X)

    def complexity(self):
        return self.es.complexity()


def make_models(es):
    return {
        "ZeroR": lambda: ZeroR(),
        "OneR": lambda: OneR(),
        "Expert system": lambda: ExpertAdapter(es),
        "PRISM": lambda: PrismClassifier(),
        "Hybrid": lambda: HybridPrismExpert(es),
    }


# --------------------------------------------------------------------------- #
# E1 - main comparison
# --------------------------------------------------------------------------- #
def experiment_main(X, y, es):
    rng = np.random.default_rng(SEED)
    models = make_models(es)
    fold_rows, rep_rows, extra = [], [], []
    pooled_first = {}
    for rep in range(N_REPEATS):
        pooled = {m: np.zeros_like(y) for m in models}
        for fold, (tr, te) in enumerate(stratified_kfold(y, N_FOLDS, rng)):
            for name, make in models.items():
                model = make()
                t0 = time.perf_counter()
                model.fit(X[tr], y[tr])
                t1 = time.perf_counter()
                pred = model.predict(X[te])
                t2 = time.perf_counter()
                pooled[name][te] = pred
                s = summary(y[te], pred)
                fold_rows.append({"repeat": rep, "fold": fold, "model": name,
                                  "n_train": len(tr), "n_test": len(te),
                                  "accuracy": s["accuracy"], "macro_f1": s["macro_f1"],
                                  "fit_ms": 1000 * (t1 - t0),
                                  "predict_ms_per_instance": 1000 * (t2 - t1) / len(te),
                                  **model.complexity()})
                if name == "PRISM":
                    d = model.diagnostics(X[te])
                    extra.append({"repeat": rep, "fold": fold, **d})
        for name in models:
            rep_rows.append({"repeat": rep, "model": name, **summary(y, pooled[name])})
        if rep == 0:
            pooled_first = {k: v.copy() for k, v in pooled.items()}

    folds = pd.DataFrame(fold_rows)
    reps = pd.DataFrame(rep_rows)
    folds.to_csv(RESULTS / "e1_fold_metrics.csv", index=False)
    reps.to_csv(RESULTS / "e1_repeat_metrics.csv", index=False)
    pd.DataFrame(extra).to_csv(RESULTS / "e1_prism_coverage.csv", index=False)

    # Summary table: mean (sd) over the 10 repetitions of pooled out-of-fold predictions
    metric_cols = ["accuracy", "macro_f1", "kappa", "ordinal_mae", "severe_error_rate",
                   "f1_unacc", "f1_acc", "f1_good", "f1_vgood"]
    order = list(models)
    agg = reps.groupby("model")[metric_cols].agg(["mean", "std"]).loc[order]
    cx = folds.groupby("model")[["n_rules", "n_conditions", "mean_rule_length",
                                 "fit_ms", "predict_ms_per_instance"]].mean().loc[order]
    table = pd.concat([agg, cx], axis=1)
    table.to_csv(RESULTS / "e1_main_results.csv")

    # Statistical tests
    tests = {}
    pairs = [("PRISM", "Expert system"), ("Hybrid", "PRISM"), ("Hybrid", "Expert system")]
    n_train = int(folds["n_train"].mean())
    n_test = int(folds["n_test"].mean())
    for a, b in pairs:
        key = f"{a} vs {b}"
        tests[key] = {}
        for metric in ["accuracy", "macro_f1"]:
            da = folds[folds.model == a].sort_values(["repeat", "fold"])[metric].to_numpy()
            db = folds[folds.model == b].sort_values(["repeat", "fold"])[metric].to_numpy()
            tests[key][f"corrected_t_{metric}"] = corrected_resampled_ttest(da - db, n_train, n_test)
        tests[key]["mcnemar_repeat0"] = mcnemar(y, pooled_first[a], pooled_first[b])
    (RESULTS / "e1_statistical_tests.json").write_text(json.dumps(tests, indent=2))

    cms = {m: confusion(y, pooled_first[m]).tolist() for m in ["Expert system", "PRISM", "Hybrid"]}
    (RESULTS / "e1_confusion_matrices_repeat0.json").write_text(json.dumps(cms, indent=2))

    # Where do PRISM's errors come from?  (covered vs uncovered test cars)
    rng2 = np.random.default_rng(SEED)
    unc_err = cov_err = unc_n = 0
    es_on_unc = []
    for tr, te in stratified_kfold(y, N_FOLDS, rng2):
        p = PrismClassifier().fit(X[tr], y[tr])
        pred = p.predict(X[te])
        cov = p._match_matrix(X[te]).any(axis=1)
        wrong = pred != y[te]
        unc_err += int((wrong & ~cov).sum())
        cov_err += int((wrong & cov).sum())
        unc_n += int((~cov).sum())
        es_on_unc.extend((es.predict_encoded(X[te][~cov]) == y[te][~cov]).tolist())
    prism_error_sources = {
        "uncovered_test_instances": unc_n,
        "errors_on_uncovered": unc_err,
        "errors_on_covered": cov_err,
        "share_of_errors_uncovered": unc_err / max(unc_err + cov_err, 1),
        "prism_accuracy_on_covered": 1 - cov_err / (len(y) - unc_n),
        "prism_accuracy_on_uncovered": 1 - unc_err / max(unc_n, 1),
        "expert_accuracy_on_uncovered": float(np.mean(es_on_unc)) if es_on_unc else None,
    }
    (RESULTS / "e1_prism_error_sources.json").write_text(json.dumps(prism_error_sources, indent=2))
    return table, tests, cms, reps, prism_error_sources


# --------------------------------------------------------------------------- #
# E2 - learning curves
# --------------------------------------------------------------------------- #
def experiment_learning_curve(X, y, es, fractions=(0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9),
                              repeats=30):
    rng = np.random.default_rng(SEED + 1)
    rows = []
    all_idx = np.arange(len(y))
    for f in fractions:
        for r in range(repeats):
            tr = stratified_sample(y, f, rng)
            te = np.setdiff1d(all_idx, tr)
            models = {"Expert system": ExpertAdapter(es), "PRISM": PrismClassifier(),
                      "Hybrid": HybridPrismExpert(es)}
            for name, model in models.items():
                model.fit(X[tr], y[tr])
                s = summary(y[te], model.predict(X[te]))
                row = {"fraction": f, "n_train": len(tr), "repeat": r, "model": name,
                       "accuracy": s["accuracy"], "macro_f1": s["macro_f1"]}
                if name == "PRISM":
                    row.update(model.diagnostics(X[te]))
                    row.update(model.complexity())
                rows.append(row)
    lc = pd.DataFrame(rows)
    lc.to_csv(RESULTS / "e2_learning_curve_raw.csv", index=False)
    agg = lc.groupby(["model", "fraction"])[["n_train", "accuracy", "macro_f1", "coverage", "n_rules"]].agg(["mean", "std"])
    agg.to_csv(RESULTS / "e2_learning_curve_summary.csv")
    return lc


# --------------------------------------------------------------------------- #
# E3 - label-noise robustness
# --------------------------------------------------------------------------- #
def add_label_noise(y, rate, rng, k=len(CLASSES)):
    y_noisy = y.copy()
    n_flip = int(round(rate * len(y)))
    idx = rng.choice(len(y), size=n_flip, replace=False)
    for i in idx:  # replace with a DIFFERENT class chosen uniformly at random
        y_noisy[i] = rng.choice([c for c in range(k) if c != y[i]])
    return y_noisy


def experiment_noise(X, y, es, rates=(0.0, 0.05, 0.1, 0.2, 0.3, 0.4), repeats=5):
    rng = np.random.default_rng(SEED + 2)
    rows = []
    for rate in rates:
        for r in range(repeats):
            for fold, (tr, te) in enumerate(stratified_kfold(y, N_FOLDS, rng)):
                y_tr = add_label_noise(y[tr], rate, rng)
                models = {"Expert system": ExpertAdapter(es), "PRISM": PrismClassifier(),
                          "Hybrid": HybridPrismExpert(es)}
                for name, model in models.items():
                    model.fit(X[tr], y_tr)
                    s = summary(y[te], model.predict(X[te]))     # evaluated on CLEAN labels
                    row = {"noise": rate, "repeat": r, "fold": fold, "model": name,
                           "accuracy": s["accuracy"], "macro_f1": s["macro_f1"]}
                    if name == "PRISM":
                        row.update(model.complexity())
                        row["clashes"] = model.n_clashes_
                        row.update(model.diagnostics(X[te]))
                    rows.append(row)
    nz = pd.DataFrame(rows)
    nz.to_csv(RESULTS / "e3_noise_raw.csv", index=False)
    agg = nz.groupby(["model", "noise"])[["accuracy", "macro_f1", "n_rules", "clashes", "coverage"]].agg(["mean", "std"])
    agg.to_csv(RESULTS / "e3_noise_summary.csv")
    return nz


# --------------------------------------------------------------------------- #
# E4 - knowledge-base analysis
# --------------------------------------------------------------------------- #
def experiment_knowledge(df, X, y, es):
    verification = es.verify(attribute_space())
    (RESULTS / "e4_kb_verification.json").write_text(json.dumps(verification, indent=2))
    (RESULTS / "e4_expert_system_rules.txt").write_text(es.rule_listing())

    # Rule-level error attribution: which CAR-layer rule made each decision?
    results = es.predict_with_traces(df)
    fired, wrong = Counter(), Counter()
    for res, truth in zip(results, y):
        final_rule = res.trace[-1]
        fired[final_rule.name] += 1
        wrong[final_rule.name] += res.conclusion != CLASSES[truth]
    attribution = pd.DataFrame([
        {"rule": str(r), "name": r.name, "fired": fired[r.name], "errors": wrong[r.name],
         "precision": 1 - wrong[r.name] / fired[r.name] if fired[r.name] else np.nan}
        for r in es.rules if r.conclusion[0] == "car"
    ])
    attribution.to_csv(RESULTS / "e4_es_rule_attribution.csv", index=False)
    mean_chain = float(np.mean([len(r.trace) for r in results]))

    # Full-data PRISM rule set (for inspection; NOT used for evaluation)
    prism_full = PrismClassifier().fit(X, y)
    (RESULTS / "e4_prism_rules_full_data.txt").write_text(prism_full.rule_listing())
    oner = OneR().fit(X, y)
    (RESULTS / "e4_oner_rules_full_data.txt").write_text(oner.rule_listing())

    examples = [
        {"buying": "low", "maint": "med", "doors": "4", "persons": "4", "lug_boot": "big", "safety": "high"},
        {"buying": "vhigh", "maint": "vhigh", "doors": "4", "persons": "more", "lug_boot": "big", "safety": "high"},
        {"buying": "med", "maint": "med", "doors": "2", "persons": "more", "lug_boot": "small", "safety": "high"},
    ]
    (RESULTS / "e4_example_explanations.txt").write_text("\n\n".join(es.explain(e) for e in examples))
    return verification, attribution, mean_chain, prism_full


# --------------------------------------------------------------------------- #
def main():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    df = load_car_data()
    X, y = encode(df)
    es = ForwardChainingExpertSystem()

    t0 = time.time()
    print("E4 knowledge-base analysis ...")
    verification, attribution, mean_chain, prism_full = experiment_knowledge(df, X, y, es)
    print("E1 main comparison (10 x 10-fold CV) ...")
    table, tests, cms, reps, err_sources = experiment_main(X, y, es)
    print("E2 learning curves ...")
    lc = experiment_learning_curve(X, y, es)
    print("E3 label noise ...")
    nz = experiment_noise(X, y, es)

    print("Figures ...")
    plot_architecture(FIGURES / "fig1_system_architecture.png", es)
    plot_confusions(cms, FIGURES / "fig2_confusion_matrices.png")
    plot_per_class_f1(reps, FIGURES / "fig3_per_class_f1.png")
    plot_learning_curve(lc, FIGURES / "fig4_learning_curve.png")
    plot_noise(nz, FIGURES / "fig5_noise_robustness.png")

    summary_json = {
        "dataset": {"n": int(len(y)), "class_counts": {c: int((y == i).sum()) for i, c in enumerate(CLASSES)}},
        "kb_verification": verification,
        "es_mean_rules_fired_per_decision": mean_chain,
        "prism_full_data_complexity": prism_full.complexity(),
        "prism_error_sources": err_sources,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary_json, indent=2))
    pd.set_option("display.width", 200)
    print(table.round(4).to_string())
    print(json.dumps(tests, indent=2))
    print(json.dumps(summary_json, indent=2))
    print(attribution[["name", "fired", "errors", "precision"]].to_string())


if __name__ == "__main__":
    main()
