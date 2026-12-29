"""
src/kernel_tree.py — SVM (RBF kernel) and Decision Tree models with their interpretation.

Owner: Member 4. Other members only CALL the functions here and do not edit them.
Function names, parameters, and output formats are a contract; do not change them without discussion.

Contract functions (called through pipeline.py or directly):
    get_model(model_code)                         -> sklearn estimator ("svm" / "dt")
    PARAM_GRIDS                                   -> tuning grids with the "clf__" prefix
    dt_rules(pipe, feature_names, max_depth)      -> if-then rule text (export_text)
    dt_importance(pipe, feature_names, *, scenario, imbalance)
                                                  -> table with config.IMP_COLUMNS (method="mdi")

Additional helpers (used by notebook 06b, optional for other members):
    dt_leaf_table(pipe, X, y)                     -> one row per leaf: rule, class, purity
    save_importance(df)                           -> results/tables/imp_{method}_{model}_{scenario}_{imbalance}.csv

Notes:
- SVM uses RobustScaler (set by pipeline.build_pipeline). DT is not scaled,
  so the thresholds in the DT rules are in the original units of the features.
- probability=True in SVC is required so that ROC-AUC (roc_auc_ovr) can be computed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, export_text

from src import config

MODEL_CODES = ("svm", "dt")


# ---------------------------------------------------------------------------
# 1. Estimators and hyperparameter grids
# ---------------------------------------------------------------------------
def get_model(model_code: str):
    """"svm" -> SVC(kernel="rbf", probability=True, random_state=config.RANDOM_STATE)
    "dt"  -> DecisionTreeClassifier(random_state=config.RANDOM_STATE)
    Any other code -> ValueError. probability=True is required for ROC-AUC.
    """
    if model_code == "svm":
        return SVC(kernel="rbf", probability=True, random_state=config.RANDOM_STATE)
    if model_code == "dt":
        return DecisionTreeClassifier(random_state=config.RANDOM_STATE)
    raise ValueError(f"Unknown model {model_code!r} in kernel_tree.py. Use 'svm' or 'dt'.")


# Keys carry the "clf__" prefix. The group convention limits each model to about 50 combinations.
PARAM_GRIDS: dict[str, dict] = {
    # The initial proposal C = 0.1-100 and gamma = scale/0.01/0.1/1 (16 combinations) was widened
    # by one step to C = 1000 and gamma = 10, because in the first run the best parameters of
    # scenarios B and C sat on the edge of the grid (C=100, gamma=1). This gives 25 combinations,
    # still below the limit of about 50 combinations per model.
    "svm": {                                   # 5 x 5 = 25 combinations
        "clf__C": [0.1, 1, 10, 100, 1000],
        "clf__gamma": ["scale", 0.01, 0.1, 1, 10],
    },
    "dt": {                                    # 5 x 3 x 2 = 30 combinations
        "clf__max_depth": [3, 5, 8, 12, None],
        "clf__min_samples_leaf": [1, 5, 10],
        "clf__criterion": ["gini", "entropy"],
    },
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _dt_step(pipe) -> DecisionTreeClassifier:
    """Return the "clf" step and check that it is a fitted Decision Tree."""
    clf = pipe.named_steps[config.STEP_CLF] if hasattr(pipe, "named_steps") else pipe
    if not isinstance(clf, DecisionTreeClassifier):
        raise TypeError(f"Step '{config.STEP_CLF}' is not a DecisionTreeClassifier: {type(clf).__name__}")
    if not hasattr(clf, "tree_"):
        raise ValueError("The Decision Tree is not fitted yet. Call pipe.fit(X_train, y_train) first.")
    return clf


def _class_names(clf) -> list[str]:
    """Class names in the order of clf.classes_ (target codes 0-6 -> config.CLASS_NAMES)."""
    return [config.CLASS_NAMES[int(c)] for c in clf.classes_]


def _check_feature_names(clf, feature_names) -> list[str]:
    feature_names = list(feature_names)
    if len(feature_names) != clf.n_features_in_:
        raise ValueError(f"The number of feature_names ({len(feature_names)}) does not match the number of "
                         f"features used by the model ({clf.n_features_in_}).")
    return feature_names


# ---------------------------------------------------------------------------
# 2. Decision Tree interpretation
# ---------------------------------------------------------------------------
def dt_rules(pipe, feature_names, max_depth: int | None = None, *, decimals: int = 3) -> str:
    """If-then rule text from sklearn.tree.export_text (step "clf").

    max_depth limits the DISPLAYED depth (not the depth of the model).
    Leaves are written with class names (Pastry, Z_Scratch, ...), not codes 0-6.
    """
    clf = _dt_step(pipe)
    kwargs = {"max_depth": max_depth} if max_depth is not None else {"max_depth": 10 ** 6}
    return export_text(clf, feature_names=_check_feature_names(clf, feature_names),
                       class_names=_class_names(clf), decimals=decimals, **kwargs)


def dt_importance(pipe, feature_names, *, scenario: str, imbalance: str) -> pd.DataFrame:
    """Decision Tree feature_importances_ (MDI) in the standard table format.

    Returns a DataFrame with columns config.IMP_COLUMNS, method="mdi", class_name="all",
    sorted from the largest importance.
    """
    clf = _dt_step(pipe)
    feature_names = _check_feature_names(clf, feature_names)
    df = pd.DataFrame({
        "model": "dt",
        "scenario": scenario,
        "imbalance": imbalance,
        "method": "mdi",
        "class_name": "all",
        "feature": feature_names,
        "importance": clf.feature_importances_,
    }, columns=config.IMP_COLUMNS)
    return df.sort_values("importance", ascending=False, ignore_index=True)


def dt_leaf_table(pipe, X, y, feature_names=None, *, decimals: int = 3) -> pd.DataFrame:
    """One row per tree leaf: the full rule from the root to the leaf and its statistics.

    Statistics are computed from the ORIGINAL X/y rows that reach the leaf (not SMOTE
    samples), so n and purity can be read as they are even if the model was trained
    with SMOTE or class_weight.

    Columns: leaf_id, depth, rule, predicted (class predicted by the leaf), n,
    n_predicted (number of rows of the predicted class in the leaf), purity (= n_predicted / n),
    recall_share (= share of all rows of the predicted class captured by this leaf),
    then one count column per class.
    """
    clf = _dt_step(pipe)
    feature_names = _check_feature_names(clf, feature_names if feature_names is not None else X.columns)
    names = _class_names(clf)

    # Pass the rows through the steps before clf (scaler/sampler are "passthrough" for dt)
    X_in = X
    for name, step in pipe.steps[:-1] if hasattr(pipe, "steps") else []:
        if step != "passthrough" and hasattr(step, "transform"):
            X_in = step.transform(X_in)
    y_arr = np.asarray(y).astype(int)

    t = clf.tree_
    # Walk each root -> leaf path and keep the lower/upper bound of every feature along it
    paths: dict[int, dict] = {}
    depth: dict[int, int] = {}
    stack = [(0, {}, 0)]
    while stack:
        node, bounds, d = stack.pop()
        if t.children_left[node] == t.children_right[node]:      # leaf
            paths[node], depth[node] = bounds, d
            continue
        f, thr = feature_names[t.feature[node]], float(t.threshold[node])
        lo, hi = bounds.get(f, (None, None))
        left = {**bounds, f: (lo, thr if hi is None else min(hi, thr))}     # f <= thr
        right = {**bounds, f: (thr if lo is None else max(lo, thr), hi)}   # f > thr
        stack.append((t.children_right[node], right, d + 1))
        stack.append((t.children_left[node], left, d + 1))

    def _fmt(v):
        return f"{round(v, decimals):.10g}"

    def _rule(bounds):
        # Two conditions on the same feature are merged, e.g. "133.5 < Maximum_of_Luminosity <= 140.5"
        parts = []
        for f, (lo, hi) in bounds.items():
            if lo is not None and hi is not None:
                parts.append(f"{_fmt(lo)} < {f} <= {_fmt(hi)}")
            elif lo is not None:
                parts.append(f"{f} > {_fmt(lo)}")
            else:
                parts.append(f"{f} <= {_fmt(hi)}")
        return " AND ".join(parts) if parts else "(all data)"

    leaf_of = clf.apply(X_in)                   # a DataFrame stays a DataFrame (feature names match)
    total_per_class = pd.Series(y_arr).value_counts()
    rows = []
    for leaf, conds in paths.items():
        mask = leaf_of == leaf
        pred = names[int(np.argmax(t.value[leaf][0]))]
        pred_code = config.CLASS_TO_CODE[pred]
        counts = pd.Series(y_arr[mask]).value_counts()
        n = int(mask.sum())
        n_pred = int(counts.get(pred_code, 0))
        row = {"leaf_id": int(leaf), "depth": depth[leaf], "rule": _rule(conds),
               "predicted": pred, "n": n, "n_predicted": n_pred,
               "purity": n_pred / n if n else np.nan,
               "recall_share": n_pred / total_per_class.get(pred_code, np.nan)}
        for code, cname in enumerate(config.CLASS_NAMES):
            row[cname] = int(counts.get(code, 0))
        rows.append(row)
    out = pd.DataFrame(rows)
    out["predicted"] = pd.Categorical(out["predicted"], categories=config.CLASS_NAMES, ordered=True)
    return out.sort_values(["predicted", "n_predicted"], ascending=[True, False],
                           ignore_index=True)


# ---------------------------------------------------------------------------
# 3. Save importance tables
# ---------------------------------------------------------------------------
def save_importance(df: pd.DataFrame):
    """Save an importance table (columns config.IMP_COLUMNS) to results/tables/ using
    the pattern config.IMP_PATTERN, e.g. imp_mdi_dt_A_cw.csv. Returns the file path."""
    if list(df.columns) != config.IMP_COLUMNS:
        raise ValueError(f"Columns must be {config.IMP_COLUMNS}, got {list(df.columns)}")
    meta = {}
    for col in ["model", "scenario", "imbalance", "method"]:
        vals = df[col].unique()
        if len(vals) != 1:
            raise ValueError(f"Column {col!r} must hold a single value, found {list(vals)}")
        meta[col] = vals[0]
    if meta["model"] not in MODEL_CODES:
        raise ValueError(f"kernel_tree.save_importance is only for {MODEL_CODES}, not {meta['model']!r}")
    config.RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    path = config.RESULTS_TABLES / config.IMP_PATTERN.format(**meta)
    df.to_csv(path, index=False)
    print(f"[save] {path.relative_to(config.ROOT)}")
    return path
