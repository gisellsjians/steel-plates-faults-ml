# Separating Defect Features from Production Context: A Shortcut Learning Analysis of Steel Plate Fault Classification

Final project of the **Supervised Machine Learning** course, Department of Statistics, Institut Teknologi Sepuluh Nopember (ITS).

## Research question

> Do classifiers recognize steel plate defects from their **physical characteristics**, or from the
> **production context** in which they occur (steel type, plate thickness, conveyor length)?

Prior studies on the Steel Plates Faults dataset focused on accuracy and used random validation.
This project tests whether the production-context features act as a *shortcut* by comparing
four feature scenarios (A: all features, B: physical only, C: context only, D: physical + absolute
coordinates, for the best ensemble model only) and two validation schemes (random CV vs
production-grouped CV).

## Members

| Member | Name | Role |
|---|---|---|
| 1 | Elena Miska Faradisa (5052241022)| Data & Pipeline |
| 2 | Alycia Zada (5052241034) | EDA & Data Description |
| 3 | Annisa Maulida Zahro (5052241038) | Linear & Distance Models (LR, KNN) |
| 4 | Inessa Regina Angelica Munda (5052241037) | Kernel & Tree Models (SVM, DT) |
| 5 | Ghisele Valerin Sharent Milano (5052241005) | Ensemble Models (RF, XGBoost), permutation importance, SHAP |
| 6 | Kiranna Indy (5052241014) | Evaluation & Literature |

## Installation

Use **Python 3.11 or 3.12** (tested). The code also runs on Python 3.9.
Python 3.13 is **not supported**, because the pinned `numpy==1.26.4` has no build for it.

```bash
git clone https://github.com/gisellsjians/steel-plates-faults-ml
cd steel-plates-faults-ml
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Mac/Linux
pip install -r requirements.txt
```

On macOS, XGBoost also needs the OpenMP runtime: `brew install libomp`.

Run Jupyter from the repo root (`jupyter lab`), or open the repo root folder in VS Code and select the
`.venv` kernel. The first cell of every notebook adds the repo root to `sys.path`, so
`from src import config, data` works right away.

## Using the data (for all members)

```python
from src import data, pipeline, config

X_train, X_test, y_train, y_test = data.load_split("B")   # scenario A/B/C/D
groups = data.load_groups()                                # for StratifiedGroupKFold
pipe = pipeline.build_pipeline("rf", "smote")              # model x imbalance strategy
```

`X_test` and `y_test` may only be used by Member 6 in notebook 05b.

## Repository structure

```
data/raw/            Original UCI data (never modified)
data/processed/      train.csv and test.csv (created once in notebook 01)
src/                 Shared code (see docs/conventions.md for the owner of each file)
notebooks/           Notebooks in run order, see below
results/tables/      CV, test, hyperparameter, and importance tables
results/figures/     PNG figures
docs/                Conventions and variable dictionary
```

## Notebook order

Run the notebooks in this order. Each phase uses the results of the phase before it.

| Phase | Notebook | Owner | Content |
|---|---|---|---|
| 1 · Foundation | `01_data_preparation` | Member 1 | Data validation, formula verification, train/test split |
| | `02_eda` | Member 2 | Class and feature profiles, pilot test |
| | `03_pipeline` | Member 1 | End-to-end foundation check |
| 2 · Modelling | `04a_modeling_linear` | Member 3 | LR, KNN × A/B/C |
| | `04b_modeling_kernel_tree` | Member 4 | SVM, DT × A/B/C |
| | `04c_modeling_ensemble` | Member 5 | RF, XGBoost × A/B/C/D |
| | `04d_group_cv` | Member 1 | Random CV vs production-grouped CV (after 04a–04c) |
| 3 · Evaluation | `05a_cv_summary` | Member 6 | CV summary, statistical tests, final configurations |
| | `05b_test_evaluation` | Member 6 | The only notebook that opens the test data |
| 4 · Interpretation | `06a_interpret_linear` | Member 3 | LR coefficients |
| | `06b_interpret_tree` | Member 4 | Decision rules and MDI |
| | `06c_interpret_ensemble` | Member 5 | Permutation importance and SHAP |
| | `06d_defect_fingerprints` | Member 2 | Defect fingerprints across methods |

Notebooks 01 and 03 must run (and pass) before Phase 2 starts.

## Main results

Final configuration in every scenario: XGBoost. Test-set Macro-F1 (389 rows, evaluated once, 95% bootstrap CI):

| Scenario | Features | Test Macro-F1 |
|---|---|---|
| A | All 26 features | 0.812 (0.757–0.855) |
| B | 19 physical features | 0.684 (0.627–0.734) |
| C | 3 production-context features | 0.689 (0.631–0.742) |

Scenario D (19 physical features + 4 absolute coordinates, XGBoost) was evaluated with cross-validation
only: Macro-F1 0.746 ± 0.023, compared with 0.814 in A and 0.689 in B.

Three context features perform as well as the 19 physical features. Under production-grouped CV,
Macro-F1 drops by 21–37% for every model (`results/tables/groupcv_comparison.csv`).

## Dataset

Steel Plates Faults, UCI Machine Learning Repository, CC BY 4.0 license. See `data/README.md`.
