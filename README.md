# Knowledge Engineering vs Rule Induction on the UCI Car Evaluation Dataset

**GitHub:** https://github.com/malikshayanhassan-ship-it/rule-based-car-evaluation  
**Kaggle notebook:** https://www.kaggle.com/code/shayanhassanjr/rule-based-ai-expert-system-vs-prism-on-car-data

Code, data and experiment outputs for the CPU5006-20 Artificial Intelligence
assessment **SA1 – Rule-Based AI Scientific Research Paper**.

**Research question:** How does a hand-crafted forward-chaining expert system
compare with the PRISM rule-induction algorithm in predictive performance,
interpretability, data efficiency and robustness to label noise, and can the
two be combined to outperform either alone?

## Systems (all rule-based, implemented from scratch)

| System | File | Idea |
|---|---|---|
| A: Expert system | `src/expert_system.py` | 34 hand-written production rules in 4 layers (PRICE, COMFORT, TECH, CAR); forward chaining with salience → specificity → order conflict resolution; explanation facility; knowledge-base verification |
| B: PRISM | `src/prism.py` | Cendrowska's (1987) separate-and-conquer rule induction; Laplace conflict resolution; majority-class default rule |
| C: Hybrid (extension) | `src/hybrid.py` | PRISM decides when one of its rules fires; otherwise the expert system decides |
| Baselines | `src/baselines.py` | ZeroR and OneR (Holte, 1993) |

Metrics and statistical tests (accuracy, macro-F1, Cohen's κ, ordinal error,
McNemar, corrected resampled t-test) are in `src/metrics.py`.

## Headline results (10 × stratified 10-fold CV)

| System | Accuracy | Macro-F1 | Rules |
|---|---|---|---|
| A: Expert system | 86.6 % | 0.614 | 34 |
| B: PRISM | 90.6 % | 0.774 | 218 |
| C: Hybrid | **94.8 %** | **0.788** | 252 |

The expert system beats PRISM when fewer than about 500 labelled cars are
available, and once 10 % or more of the training labels are corrupted.

## Kaggle notebook

**Kaggle:** https://www.kaggle.com/code/shayanhassanjr/rule-based-ai-expert-system-vs-prism-on-car-data

`kaggle_rule_based_car_evaluation.ipynb` contains all of the code. It runs the unit tests and
experiments E1–E4, and shows every table and figure inline. On Kaggle, open it and press
**Run All**; it takes about five minutes on a CPU.

The notebook looks for the dataset under `/kaggle/input` and checks that it is the Car Evaluation data.
If no dataset is attached, it falls back to an embedded copy of the UCI file, verified by checksum.

## How to run (locally or in Visual Studio Code)

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

python -m tests.test_systems    # 6 unit tests
python demo.py                  # explains decisions for the sample cars
python demo.py --buying low --maint med --doors 4 --persons 4 --lug_boot big --safety high
python run_experiments.py       # reproduces every table and figure (~4 minutes)
```

In Visual Studio Code: open this folder, install the Python extension, choose the `.venv`
interpreter, then run the commands above in the integrated terminal or open the notebook.

## Repository layout

```
kaggle_rule_based_car_evaluation.ipynb   the Kaggle notebook (all code + results)
data/       car.data, car.names (UCI), sample_cars.csv (demo input)
src/        the rule-based systems, metrics and plotting code
tests/      unit tests
results/    CSV / JSON / TXT outputs of experiments E1-E4
figures/    the five figures used in the paper (300 dpi PNG)
```

Key outputs: `results/e1_main_results.csv`, `results/e1_statistical_tests.json`,
`results/e4_es_rule_attribution.csv`, `results/e4_expert_system_rules.txt`,
`results/e4_prism_rules_full_data.txt`, `results/e4_example_explanations.txt`.

## Data

Bohanec, M. (1988) *Car Evaluation* [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5JP48 – licensed under CC BY 4.0.


