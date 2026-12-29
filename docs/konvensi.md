# Project Conventions

This document lists the shared decisions that every member must follow. The values are stored in `src/config.py`. Any change must first be agreed in the group.

## 1. Reproducibility and data split

| Decision | Value | Reason |
|---|---|---|
| Random seed | `42` | Used in the split, CV, SMOTE, and every model so that results can be reproduced |
| Split | Stratified 80:20 | The smallest class (Dirtiness, 55 rows) still has about 11 rows in the test set |
| Creating the test set | Once, by Member 1, then committed | Every member uses exactly the same rows |
| CV for tuning | Stratified 5-fold | Stable enough for 1,552 training rows and not too heavy |
| CV for the final evaluation | Stratified 5-fold × 3 repeats (15 scores) | Gives a more reliable mean ± standard deviation and allows statistical tests between models |
| Group-based CV | StratifiedGroupKFold, 5 folds | Group = combination of steel type, plate thickness, and Length_of_Conveyer, to test whether performance is too optimistic |

The test data are touched only once, in notebook 05b, by Member 6.

## 2. Target

The target is stored as an integer 0–6 in the `target` column, in the original UCI column order: Pastry, Z_Scratch, K_Scatch, Stains, Dirtiness, Bumps, Other_Faults. The class names are available in the `target_name` column for figures. Integers are used because XGBoost requires them, and the fixed order makes all confusion matrices directly comparable. The spelling `K_Scatch` follows the original dataset.

## 3. Feature scenarios

`TypeOfSteel_A400` is always dropped because it is the exact complement of `TypeOfSteel_A300`.

| Scenario | Number of features | Content | Status |
|---|---|---|---|
| A | 26 | All features | Required |
| B | 19 | Physical defect characteristics: size, luminosity, shape, relative position | Required |
| C | 3 | Production context: steel type, plate thickness, Length_of_Conveyer | Required |
| D | 23 | B + absolute coordinates (X/Y Minimum/Maximum) | Optional, best model only |

Absolute coordinates are not part of scenario B because their values depend on the plate width and on the position along the coil, not on the defect. The relative position is still represented by `Edges_Index` (distance to the plate edge) and `Outside_X_Index` (defect width relative to the plate width). A pilot test with Random Forest showed that the absolute coordinates raise Macro-F1 from about 0.65 to 0.73, so their effect is large enough to be analysed separately in scenario D.

Note: `Edges_Index` and `Outside_X_Index` use Length_of_Conveyer as their denominator, so they still carry some plate-width information. This is reported as a limitation.

## 4. Models, imbalance, and pipeline

| Code | Model | Scaling |
|---|---|---|
| `lr` | Logistic Regression | RobustScaler |
| `knn` | KNN | RobustScaler |
| `svm` | SVM (RBF) | RobustScaler |
| `dt` | Decision Tree | None |
| `rf` | Random Forest | None |
| `xgb` | XGBoost | None |

Imbalance strategies: `none`, `cw` (class_weight="balanced"), and `smote`. KNN has no class_weight, so the combination `knn` + `cw` is not run. For XGBoost, `cw` is applied through sample_weight.

The pipeline always has three steps named `scaler`, `sampler`, and `clf`. Unused steps are set to `"passthrough"`. Because the step names are fixed, every hyperparameter grid uses the `clf__` prefix, for example `clf__C` or `clf__max_depth`. SMOTE sits inside the pipeline, so it is applied to the training folds only.

Tuning is done with `evaluate.tune()` (GridSearchCV with `scoring="f1_macro"` and `cv=get_cv("strat")`), so every model is tuned in the same way. For fairness, each model is limited to about 50 hyperparameter combinations.

## 5. Metrics

The primary metric for tuning and model selection is **Macro-F1**, because it gives every class the same weight, so the minority classes are not drowned out by Other_Faults.

Metrics that are always reported: accuracy, balanced_accuracy, f1_macro, precision_macro, recall_macro, and roc_auc_ovr (macro, one-vs-rest). Per-class metrics (precision, recall, F1, support) are stored in separate tables.

## 6. Result-table format

All tables are created through `evaluate.py`. Do not build them by hand.

Score tables (`cv_...` and `test_...`), one row per fold:

```
model, scenario, imbalance, cv_type, split, repeat, fold,
accuracy, balanced_accuracy, f1_macro, precision_macro, recall_macro, roc_auc_ovr, fit_time_s
```

Per-class tables (`cvclass_...` and `testclass_...`), one row per class per fold:

```
model, scenario, imbalance, cv_type, split, repeat, fold,
class_name, precision, recall, f1, support
```

This long format was chosen so that all files can be combined with `pd.concat` and summarised with `groupby` without any adjustment.

## 7. File naming

| Type | Pattern | Example |
|---|---|---|
| CV scores | `cv_{model}_{scenario}_{imbalance}_{cv_type}.csv` | `cv_rf_B_smote_strat.csv` |
| CV scores per class | `cvclass_{...}.csv` | `cvclass_rf_B_smote_strat.csv` |
| Test scores | `test_{model}_{scenario}_{imbalance}.csv` | `test_rf_B_smote.csv` |
| Test scores per class | `testclass_{...}.csv` | `testclass_rf_B_smote.csv` |
| Best hyperparameters | `params_{model}_{scenario}_{imbalance}.json` | `params_rf_B_smote.json` |
| Saved model | `{model}_{scenario}_{imbalance}.joblib` | `rf_B_smote.joblib` |
| Figure | `fig{notebook number}_{description}.png` | `fig06_shap_stains_xgb_B.png` |

Everything is lowercase except the scenario code (A/B/C/D). Use underscores, not spaces or hyphens.

## 8. File ownership

Each file is edited by one person only. Other members may call its functions or read its results. If a change is needed, ask the owner.

| Member | Files |
|---|---|
| 1 | `src/config.py`, `src/data.py`, `src/features.py`, `src/pipeline.py`, `src/dev_stubs.py`, notebooks 01, 03, 04d, `README.md`, `data/README.md`, `docs/konvensi.md`, `requirements.txt`, `.gitignore` |
| 2 | Notebooks 02 and 06d, `docs/kamus_variabel.md`, final slides in `reports/slides/` |
| 3 | `src/linear.py` (lr, knn), notebooks 04a and 06a, `docs/meeting_notes.md` |
| 4 | `src/kernel_tree.py` (svm, dt), notebooks 04b and 06b |
| 5 | `src/ensemble.py` (rf, xgb, permutation importance, SHAP), notebooks 04c and 06c |
| 6 | `src/evaluate.py`, notebooks 05a and 05b, `docs/literature_review.md`, report in `reports/final-report/` |

Function names, parameters, and output formats in every file are a contract. The owner may change the body of a function at any time, but the contract may only change after a group discussion.

Importance tables from interpretation use the pattern `imp_{method}_{model}_{scenario}_{imbalance}.csv` with the columns `model, scenario, imbalance, method, class_name, feature, importance` (method: coef, mdi, perm, shap).

## 9. Environment

Use Python 3.11 or 3.12 and install the libraries from `requirements.txt` (the versions are tested together). The code also runs on Python 3.9. Python 3.13 is not supported. A virtual environment is recommended:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Mac/Linux
pip install -r requirements.txt
```

On macOS, XGBoost also needs `brew install libomp`.

Notebooks import the modules with `from src import config, data, evaluate`. Run Jupyter from the repo root, or add the repo root to `sys.path` in the first cell of the notebook.

## 10. Technical decisions in the foundation (Member 1)

The points below are not part of the function contracts, but they affect how the other members use the foundation.

| Decision | Reason |
|---|---|
| `make_split()` does not overwrite `train.csv`/`test.csv` if the new content would differ. If it is the same, nothing happens | Only one version of the split may exist. Re-running notebook 01 is always safe |
| `train.csv`/`test.csv` do not store the original row index | Follows the contract (same columns as `load_raw()`). Leakage is checked through the index overlap before saving and the row overlap after saving |
| Outliers are not removed | Extreme area/luminosity values are characteristics of large defects. RobustScaler is used for lr/knn/svm, and tree models are not sensitive to scale |
| `load_raw()` renames `K_Scratch` to `K_Scatch` if it is present | A safeguard in case someone uses a non-UCI copy of the dataset (e.g. Kaggle) |
| `load_split()` and `load_groups()` run light assertions on every call | Row counts (1,552/389), the number of features per scenario, and that the target is not included as a feature |
| `get_features()` and `get_param_grid()` return copies | Changing a list or grid in a notebook does not change `config.py` or the modelling file |
| `get_param_grid()` rejects keys without the `clf__` prefix | A wrong parameter name is reported at once instead of being silently ignored by GridSearchCV |
| `build_pipeline()` sets `class_weight="balanced"` first and then applies `params` | If `class_weight` is ever tuned, the tuned value takes effect |
| `src/dev_stubs.py` (fallback models) is only for notebook 03 | The pipeline test can run before `linear.py`/`kernel_tree.py`/`ensemble.py` are finished. It must not be used for reported results |
| The descriptive tables of notebook 01 have the `data_` prefix | `data_verifikasi_rumus.csv`, `data_outlier_iqr.csv`, `data_proporsi_kelas.csv`. They do not clash with the `cv_/test_/params_/imp_` patterns |
| Production-group labels are built from the training data only in `load_groups()` | The groups are only used for CV on the training data. The test data are not touched |
