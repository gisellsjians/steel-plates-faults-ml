"""
src/evaluate.py — Shared evaluation utilities.

Owner: Member 6. Other members only call the functions here and do not edit them.
All result tables must be created through these functions so that their format is uniform.
Function names, parameters, and output shapes are a contract.

All values (seed, folds, classes, metrics, table columns, file name patterns) are taken
from src/config.py. Table formats follow docs/conventions.md.md sections 6 and 7.

Contract functions (model/scenario/imbalance MUST be passed as keywords):
    get_cv(cv_type, repeats)
    tune(pipe, param_grid, X, y, *, model, scenario, imbalance) -> (best_params, cv_results)
    compute_metrics(y_true, y_pred, y_proba)                    -> (dict, df_per_class)
    evaluate_cv(pipe, X, y, *, model, scenario, imbalance, cv_type, repeats, groups)
                                                                -> (df_fold, df_class)
    evaluate_test(pipe, X_train, y_train, X_test, y_test, *, model, scenario, imbalance)
                                                                -> (df, df_class, y_pred)
    save_results(df, kind)                                      -> path

Additional arguments are optional and their defaults do not change the contract:
    evaluate_cv(..., on_error="raise"), evaluate_test(..., include_train=False,
    save_model=False, return_details=False), get_cv("group", repeats>1).

Additional helpers:
    load_params(model, scenario, imbalance)       -> 04d, 06c, 05a/05b
    load_results(kind)                            -> 05a
    summarize_cv(df), format_mean_std(summary)    -> 05a
    friedman_wilcoxon(df)                         -> 05a

Example in notebook 04x:
    from src import config, data, pipeline, evaluate
    X_tr, _, y_tr, _ = data.load_split("A")          # X_test is not used in 04x
    pipe = pipeline.build_pipeline("rf", "smote")
    best, _ = evaluate.tune(pipe, pipeline.get_param_grid("rf"), X_tr, y_tr,
                            model="rf", scenario="A", imbalance="smote")
    pipe = pipeline.build_pipeline("rf", "smote", params=best)
    df_fold, df_class = evaluate.evaluate_cv(pipe, X_tr, y_tr,
                                             model="rf", scenario="A", imbalance="smote")
    evaluate.save_results(df_fold, "cv")             # -> cv_rf_A_smote_strat.csv
    evaluate.save_results(df_class, "cvclass")       # -> cvclass_rf_A_smote_strat.csv

Example in notebook 04d (group-based CV):
    groups = data.load_groups()
    df_fold, df_class = evaluate.evaluate_cv(pipe, X_tr, y_tr,
                                             model="rf", scenario="A", imbalance="smote",
                                             cv_type="group", groups=groups)
    evaluate.save_results(df_fold, "cv")             # -> cv_rf_A_smote_group.csv
"""
from __future__ import annotations

import json
import time
import warnings
from itertools import combinations

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedGroupKFold,
    StratifiedKFold,
)
from sklearn.utils.class_weight import compute_sample_weight

from src import config

LABELS = list(range(len(config.CLASS_NAMES)))   # target 0-6, in config.CLASS_NAMES order
CV_KINDS = ("cv", "cvclass")                      # config.TABLE_PATTERN
TEST_KINDS = ("test", "testclass")                # config.TEST_PATTERN


# ---------------------------------------------------------------------------
# 1. CV schemes
# ---------------------------------------------------------------------------
class RepeatedStratifiedGroupKFold:
    """StratifiedGroupKFold repeated with different seeds (RANDOM_STATE + r).

    sklearn does not provide a repeated version. It is used so that group CV (04d)
    also yields 15 scores and is comparable with random CV (5 folds x 3 repeats).
    """

    def __init__(self, n_splits=config.CV_FOLDS, n_repeats=1, random_state=config.RANDOM_STATE):
        self.n_splits, self.n_repeats, self.random_state = n_splits, n_repeats, random_state

    def split(self, X, y, groups):
        for r in range(self.n_repeats):
            cv = StratifiedGroupKFold(n_splits=self.n_splits, shuffle=True,
                                      random_state=self.random_state + r)
            yield from cv.split(X, y, groups)

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits * self.n_repeats


def get_cv(cv_type: str = "strat", repeats: int = 1):
    """CV object, always config.CV_FOLDS (5) folds and seed config.RANDOM_STATE (42).

    cv_type="strat", repeats=1  -> StratifiedKFold (used by tune())
    cv_type="strat", repeats>1  -> RepeatedStratifiedKFold (evaluation, 5 x 3)
    cv_type="group", repeats=1  -> StratifiedGroupKFold(shuffle=True)
    cv_type="group", repeats>1  -> StratifiedGroupKFold repeated with seeds 42, 43, ...
                                   (extension so that group CV also gives 15 scores. Needs groups)
    For tuning (GridSearchCV) use get_cv("strat", repeats=1).
    """
    if cv_type not in config.CV_TYPES:
        raise ValueError(f"Unknown cv_type {cv_type!r}. Options: {config.CV_TYPES}")
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    if cv_type == "strat":
        if repeats == 1:
            return StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True,
                                   random_state=config.RANDOM_STATE)
        return RepeatedStratifiedKFold(n_splits=config.CV_FOLDS, n_repeats=repeats,
                                       random_state=config.RANDOM_STATE)
    if repeats == 1:
        return StratifiedGroupKFold(n_splits=config.CV_FOLDS, shuffle=True,
                                    random_state=config.RANDOM_STATE)
    return RepeatedStratifiedGroupKFold(n_splits=config.CV_FOLDS, n_repeats=repeats,
                                        random_state=config.RANDOM_STATE)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _fit_params(model: str, imbalance: str, y) -> dict:
    """xgb has no class_weight. For xgb + cw a balanced sample_weight is used
    (see pipeline.build_pipeline and conventions section 4)."""
    if model == "xgb" and imbalance == "cw":
        return {f"{config.STEP_CLF}__sample_weight":
                compute_sample_weight("balanced", np.asarray(y))}
    return {}


def _predict_proba(est, X):
    """Probabilities with columns ordered as LABELS, None if not available."""
    try:
        proba = est.predict_proba(X)
    except (AttributeError, NotImplementedError):
        return None
    classes = [int(c) for c in getattr(est, "classes_", LABELS)]
    out = np.zeros((proba.shape[0], len(LABELS)))
    for j, c in enumerate(classes):
        out[:, LABELS.index(c)] = proba[:, j]
    return out


def _to_builtin(obj):
    """Convert numpy types to Python types so that they can be written to JSON."""
    if isinstance(obj, dict):
        return {k: _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _rows(X, idx):
    return X.iloc[idx] if hasattr(X, "iloc") else np.asarray(X)[idx]


def _params_path(model, scenario, imbalance):
    return config.RESULTS_TABLES / config.PARAMS_PATTERN.format(
        model=model, scenario=scenario, imbalance=imbalance)


# ---------------------------------------------------------------------------
# 2. Tuning
# ---------------------------------------------------------------------------
def tune(pipe, param_grid: dict, X, y, *, model: str, scenario: str, imbalance: str,
         n_jobs: int = -1, verbose: int = 0, save: bool = True):
    """GridSearchCV with scoring=config.PRIMARY_METRIC and cv=get_cv("strat"),
    then save the best parameters to results/tables/params_{model}_{scenario}_{imbalance}.json.

    The JSON holds the best_params dict ONLY (no metadata), because notebooks 04b/04c/04d
    read it with json.loads(...) and pass it directly to build_pipeline().

    Returns
    -------
    (best_params, cv_results)
        best_params : dict with "clf__" prefixes, ready for
                      pipeline.build_pipeline(model, imbalance, params=best_params)
        cv_results  : GridSearchCV cv_results_ as a DataFrame, sorted by rank_test_score
    """
    gs = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring=config.PRIMARY_METRIC,
        cv=get_cv("strat"),
        n_jobs=n_jobs,
        refit=False,
        verbose=verbose,
        error_score="raise",
    )
    t0 = time.perf_counter()
    gs.fit(X, y, **_fit_params(model, imbalance, y))
    elapsed = time.perf_counter() - t0

    best_params = _to_builtin(gs.best_params_)
    n_candidates = len(gs.cv_results_["params"])
    if n_candidates > 60:
        warnings.warn(f"{model}: {n_candidates} grid combinations; the convention limits this to about 50.")

    if save:
        path = _params_path(model, scenario, imbalance)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(best_params, f, indent=2, ensure_ascii=False)
        print(f"[tune] {model}/{scenario}/{imbalance}: {config.PRIMARY_METRIC}="
              f"{gs.best_score_:.4f} ({n_candidates} combinations, {elapsed:.1f}s) -> {path.name}")
    cv_results = pd.DataFrame(gs.cv_results_).sort_values("rank_test_score").reset_index(drop=True)
    return best_params, cv_results


def load_params(model: str, scenario: str, imbalance: str) -> dict:
    """Read params_{model}_{scenario}_{imbalance}.json -> dict with "clf__" prefixes,
    ready for pipeline.build_pipeline(model, imbalance, params=...)."""
    path = _params_path(model, scenario, imbalance)
    if not path.exists():
        raise FileNotFoundError(f"{path.name} does not exist yet. The model owner needs to run "
                                "tune() and push the result.")
    with open(path, encoding="utf-8") as f:
        params = json.load(f)
    if "best_params" in params:          # fallback for the old format that included metadata
        params = params["best_params"]
    return params


# ---------------------------------------------------------------------------
# 3. Metrics
# ---------------------------------------------------------------------------
def compute_metrics(y_true, y_pred, y_proba=None) -> tuple[dict, pd.DataFrame]:
    """Compute config.METRICS and per-class metrics.

    Returns
    -------
    overall   : dict with exactly config.METRICS (roc_auc_ovr = NaN if y_proba is None)
    per_class : DataFrame with columns class_name, precision, recall, f1, support
                (7 rows, in config.CLASS_NAMES order)
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # classes that are never predicted -> 0
        overall = {
            "accuracy": accuracy_score(y_true, y_pred),
            "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
            "f1_macro": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
            "precision_macro": precision_score(y_true, y_pred, labels=LABELS,
                                               average="macro", zero_division=0),
            "recall_macro": recall_score(y_true, y_pred, labels=LABELS,
                                         average="macro", zero_division=0),
            "roc_auc_ovr": np.nan,
        }
        if y_proba is not None:
            try:
                overall["roc_auc_ovr"] = roc_auc_score(
                    y_true, y_proba, multi_class="ovr", average="macro", labels=LABELS)
            except ValueError:   # e.g. a class missing from a group CV validation fold
                pass
        p, r, f, s = precision_recall_fscore_support(
            y_true, y_pred, labels=LABELS, zero_division=0)

    overall = {m: float(overall[m]) for m in config.METRICS}
    per_class = pd.DataFrame({
        "class_name": config.CLASS_NAMES,
        "precision": p, "recall": r, "f1": f, "support": s.astype(int),
    })
    return overall, per_class


# ---------------------------------------------------------------------------
# 4. CV evaluation (training data only)
# ---------------------------------------------------------------------------
def evaluate_cv(pipe, X, y, *, model: str, scenario: str, imbalance: str,
                cv_type: str = "strat", repeats: int = config.CV_REPEATS,
                groups=None, on_error: str = "raise",
                verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """CV evaluation of one alread tuned configuration; default 5 folds x 3 repeats.
    Test data must not be passed to this function.

    Each fold: clone the pipeline -> fit on the training folds (SMOTE runs only here
    because it sits inside the pipeline. xgb + cw gets sample_weight) -> predict the
    validation fold -> record the metrics and fit time.

    cv_type="group" requires groups=data.load_groups() (notebook 04d).
    on_error="nan": a fold that fails to fit (e.g. SMOTE has too few minority-class
    samples under group CV) is recorded as NaN with a warning instead of stopping the run.

    Returns
    -------
    df_fold  : columns config.RESULT_COLUMNS, one row per fold (split="cv")
    df_class : columns config.CLASS_RESULT_COLUMNS, one row per class per fold
    """
    if on_error not in ("raise", "nan"):
        raise ValueError("on_error must be 'raise' or 'nan'")
    y = np.asarray(y).astype(int)
    cv = get_cv(cv_type, repeats)
    if cv_type == "group":
        if groups is None:
            raise ValueError("cv_type='group' requires groups=data.load_groups()")
        groups = np.asarray(groups)
        if len(groups) != len(y):
            raise ValueError(f"Length of groups ({len(groups)}) != length of y ({len(y)})")
        splits = cv.split(X, y, groups)
    else:
        splits = cv.split(X, y)

    fold_rows, class_frames = [], []
    for i, (tr, va) in enumerate(splits):
        meta = {"model": model, "scenario": scenario, "imbalance": imbalance,
                "cv_type": cv_type, "split": "cv",
                "repeat": i // config.CV_FOLDS + 1, "fold": i % config.CV_FOLDS + 1}
        X_tr, X_va, y_tr, y_va = _rows(X, tr), _rows(X, va), y[tr], y[va]

        est = clone(pipe)
        t0 = time.perf_counter()
        try:
            est.fit(X_tr, y_tr, **_fit_params(model, imbalance, y_tr))
        except ValueError as e:
            if on_error == "raise":
                raise
            warnings.warn(f"[cv] {model}/{scenario}/{imbalance} repeat {meta['repeat']} "
                          f"fold {meta['fold']} failed to fit: {e}")
            fold_rows.append({**meta, **{m: np.nan for m in config.METRICS}, "fit_time_s": np.nan})
            continue
        fit_time = time.perf_counter() - t0

        overall, per_class = compute_metrics(y_va, est.predict(X_va), _predict_proba(est, X_va))
        fold_rows.append({**meta, **overall, "fit_time_s": fit_time})
        class_frames.append(per_class.assign(**meta))

    df_fold = pd.DataFrame(fold_rows, columns=config.RESULT_COLUMNS)
    df_class = (pd.concat(class_frames, ignore_index=True)[config.CLASS_RESULT_COLUMNS]
                if class_frames else pd.DataFrame(columns=config.CLASS_RESULT_COLUMNS))
    if verbose:
        m = config.PRIMARY_METRIC
        n_fail = int(df_fold[m].isna().sum())
        fail = f", {n_fail} folds failed" if n_fail else ""
        print(f"[cv] {model}/{scenario}/{imbalance} ({cv_type}, {len(df_fold)} folds{fail}): "
              f"{m} = {df_fold[m].mean():.4f} ± {df_fold[m].std():.4f}")
    return df_fold, df_class


# ---------------------------------------------------------------------------
# 5. Test evaluation — called ONLY in notebook 05b by Member 6
# ---------------------------------------------------------------------------
def evaluate_test(pipe, X_train, y_train, X_test, y_test, *,
                  model: str, scenario: str, imbalance: str,
                  include_train: bool = False, save_model: bool = False,
                  return_details: bool = False, verbose: bool = True):
    """Retrain on the full training data and test ONCE on the test data.
    Run only by Member 6 in notebook 05b.

    Returns (contract)
    -------
    (df_test, df_class, y_pred)
        df_test  : columns config.RESULT_COLUMNS, split="test", repeat=0, fold=0,
                   cv_type="none"
        df_class : columns config.CLASS_RESULT_COLUMNS (7 rows)
        y_pred   : array of test predictions (for the confusion matrix)

    Additional options (off by default, so the contract does not change):
        include_train=True  -> df also contains a split="train" row (score on the
                               training data) for the train vs test comparison
        save_model=True     -> save the fitted pipeline to results/models/
        return_details=True -> 4th element: dict with y_true, y_proba, estimator
    """
    y_train = np.asarray(y_train).astype(int)
    y_test = np.asarray(y_test).astype(int)

    est = clone(pipe)
    t0 = time.perf_counter()
    est.fit(X_train, y_train, **_fit_params(model, imbalance, y_train))
    fit_time = time.perf_counter() - t0

    rows, class_frames, details = [], [], {"estimator": est}
    splits = [("test", X_test, y_test)]
    if include_train:
        splits.insert(0, ("train", X_train, y_train))
    for split, Xs, ys in splits:
        y_pred, y_proba = est.predict(Xs), _predict_proba(est, Xs)
        overall, per_class = compute_metrics(ys, y_pred, y_proba)
        meta = {"model": model, "scenario": scenario, "imbalance": imbalance,
                "cv_type": "none", "split": split, "repeat": 0, "fold": 0}
        rows.append({**meta, **overall, "fit_time_s": fit_time})
        class_frames.append(per_class.assign(**meta))
        if split == "test":
            y_pred_test = np.asarray(y_pred).astype(int)
            details.update(y_true=ys, y_proba=y_proba)

    df_test = pd.DataFrame(rows, columns=config.RESULT_COLUMNS)
    df_class = pd.concat(class_frames, ignore_index=True)[config.CLASS_RESULT_COLUMNS]

    if save_model:
        config.RESULTS_MODELS.mkdir(parents=True, exist_ok=True)
        path = config.RESULTS_MODELS / config.MODEL_PATTERN.format(
            model=model, scenario=scenario, imbalance=imbalance)
        joblib.dump(est, path)
        print(f"[model] {path.relative_to(config.ROOT)}")

    if verbose:
        m = config.PRIMARY_METRIC
        sc = df_test.set_index("split")[m]
        txt = ", ".join(f"{k}={v:.4f}" for k, v in sc.items())
        print(f"[test] {model}/{scenario}/{imbalance}: {m} {txt}")
    if return_details:
        return df_test, df_class, y_pred_test, details
    return df_test, df_class, y_pred_test


# ---------------------------------------------------------------------------
# 6. Saving & loading results
# ---------------------------------------------------------------------------
def save_results(df: pd.DataFrame, kind: str):
    """Save a table to results/tables/ with a name that follows the config pattern.

    kind "cv"/"cvclass"     -> config.TABLE_PATTERN, e.g. cv_rf_B_smote_strat.csv
    kind "test"/"testclass" -> config.TEST_PATTERN,  e.g. test_rf_B_smote.csv

    model, scenario, imbalance (and cv_type for cv) are read from the df columns,
    so df must contain a single configuration.
    """
    if kind not in CV_KINDS + TEST_KINDS:
        raise ValueError(f"Unknown kind {kind!r}. Options: {CV_KINDS + TEST_KINDS}")
    expected = config.CLASS_RESULT_COLUMNS if kind.endswith("class") else config.RESULT_COLUMNS
    if list(df.columns) != expected:
        raise ValueError(f"df columns do not match the {kind} format. Use the output of "
                         f"evaluate_cv/evaluate_test unchanged.\nExpected: {expected}\nGot: {list(df.columns)}")

    keys = ["model", "scenario", "imbalance"] + (["cv_type"] if kind in CV_KINDS else [])
    vals = {}
    for k in keys:
        uniq = df[k].unique()
        if len(uniq) != 1:
            raise ValueError(f"df contains more than one value of {k}: {list(uniq)}. "
                             "Save one configuration per file.")
        vals[k] = uniq[0]

    pattern = config.TABLE_PATTERN if kind in CV_KINDS else config.TEST_PATTERN
    path = config.RESULTS_TABLES / pattern.format(kind=kind, **vals)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[save] {path.relative_to(config.ROOT)}")
    return path


def load_results(kind: str = "cv", cv_type: str | None = None) -> pd.DataFrame:
    """Combine all results/tables/{kind}_*.csv files (for 05a/05b).

    load_results("cv")                  -> all cv_*.csv (strat and group)
    load_results("cv", cv_type="strat") -> only cv_*_strat.csv
    load_results("cvclass")             -> all cvclass_*.csv
    """
    if kind not in CV_KINDS + TEST_KINDS:
        raise ValueError(f"Unknown kind {kind!r}. Options: {CV_KINDS + TEST_KINDS}")
    pattern = f"{kind}_*_{cv_type}.csv" if cv_type else f"{kind}_*.csv"
    files = sorted(config.RESULTS_TABLES.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No {pattern} files in {config.RESULTS_TABLES}")
    return pd.concat([pd.read_csv(fp) for fp in files], ignore_index=True)


# ---------------------------------------------------------------------------
# 7. Summaries & statistical tests (notebook 05a, no test data)
# ---------------------------------------------------------------------------
def summarize_cv(df_cv: pd.DataFrame, metrics=None,
                 by=("model", "scenario", "imbalance", "cv_type")) -> pd.DataFrame:
    """Mean, std, and number of folds per combination (default model x scenario x imbalance x cv_type)."""
    metrics = list(metrics or config.METRICS + ["fit_time_s"])
    agg = df_cv.groupby(list(by))[metrics].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["n_folds"] = df_cv.groupby(list(by))[config.PRIMARY_METRIC].count()
    return agg.reset_index()


def format_mean_std(summary: pd.DataFrame, metric: str = config.PRIMARY_METRIC,
                    index="model", columns="scenario", decimals: int = 3) -> pd.DataFrame:
    """Report-ready table of 'mean ± std', e.g. Macro-F1 by model x scenario.

    summary must already contain one row per (index, columns), for example the output
    of summarize_cv filtered to the best imbalance configuration of each model.
    """
    fmt = f"{{:.{decimals}f}}"
    s = summary.copy()
    s["cell"] = s[f"{metric}_mean"].map(fmt.format) + " ± " + s[f"{metric}_std"].map(fmt.format)
    keys = ([index] if isinstance(index, str) else list(index)) + \
           ([columns] if isinstance(columns, str) else list(columns))
    if s.duplicated(subset=keys).any():
        raise ValueError("More than one row per cell; filter the summary first.")
    return s.pivot(index=index, columns=columns, values="cell")


def friedman_wilcoxon(df_cv: pd.DataFrame, metric: str = config.PRIMARY_METRIC,
                      group_col: str = "model", correction: str = "holm"):
    """Friedman test, followed by pairwise Wilcoxon signed-rank tests, on the per-fold scores.

    df_cv must first be filtered to ONE configuration per value of group_col and one
    cv_type (e.g. scenario A, cv_type="strat", best imbalance per model), so that every
    group has 15 scores on the same (repeat, fold). Because all modellers use get_cv
    with the same seed, the fold assignments are identical and the paired tests are valid.

    Returns
    -------
    friedman : dict with statistic, p_value, k (number of groups), n (number of folds)
    pairwise : DataFrame a, b, median_diff (a - b), statistic, p_value, p_adj, significant
    """
    from scipy.stats import friedmanchisquare, wilcoxon

    if df_cv.duplicated(subset=[group_col, "repeat", "fold"]).any():
        raise ValueError(f"More than one score per ({group_col}, repeat, fold). Filter df_cv "
                         "to one scenario, one cv_type, and one imbalance per group.")
    wide = df_cv.pivot(index=["repeat", "fold"], columns=group_col, values=metric)
    if wide.isna().any().any():
        raise ValueError("Missing/NaN scores; all groups must have the same folds.")
    if wide.shape[1] < 3:
        raise ValueError("The Friedman test needs at least 3 groups.")

    stat, p = friedmanchisquare(*[wide[c].to_numpy() for c in wide.columns])
    friedman = {"statistic": float(stat), "p_value": float(p),
                "k": int(wide.shape[1]), "n": int(wide.shape[0])}

    rows = []
    for a, b in combinations(wide.columns, 2):
        diff = wide[a] - wide[b]
        if np.allclose(diff, 0):
            w, pw = np.nan, 1.0
        else:
            res = wilcoxon(wide[a], wide[b], zero_method="wilcox")
            w, pw = float(res.statistic), float(res.pvalue)
        rows.append({"a": a, "b": b, "median_diff": float(diff.median()),
                     "statistic": w, "p_value": pw})
    pairwise = pd.DataFrame(rows)
    pairwise["p_adj"] = _adjust_p(pairwise["p_value"].to_numpy(), correction)
    pairwise["significant"] = pairwise["p_adj"] < 0.05
    return friedman, pairwise


def _adjust_p(p, method: str = "holm"):
    """Multiple-comparison correction: 'holm' (default), 'bonferroni', or 'none'."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    if method == "none" or m == 0:
        return p
    if method == "bonferroni":
        return np.minimum(p * m, 1.0)
    if method == "holm":
        adj, running = np.empty(m), 0.0
        for rank, idx in enumerate(np.argsort(p)):
            running = max(running, (m - rank) * p[idx])
            adj[idx] = min(running, 1.0)
        return adj
    raise ValueError(f"Unknown correction method {method!r}")
