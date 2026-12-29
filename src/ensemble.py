"""
Owner: Member 5. Ensemble models (rf, xgb), permutation importance (for all models),
and SHAP. Other members only CALL the functions in this file and do not edit it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config


def get_model(model_code: str):
    """"rf"  -> RandomForestClassifier(n_estimators=500, random_state=config.RANDOM_STATE, n_jobs=-1)
    "xgb" -> XGBClassifier(objective="multi:softprob", eval_metric="mlogloss",
                           tree_method="hist", random_state=config.RANDOM_STATE, n_jobs=-1)
    Any other code -> ValueError.
    """
    # Imports live inside the function, so xgboost is loaded only when needed and a
    # libomp problem on macOS does not break `import src.ensemble` for rf.
    # Every call returns a NEW object (no estimator is shared between pipelines).
    if model_code == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(
            n_estimators=500,
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        )
    if model_code == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(
            objective="multi:softprob",
            eval_metric="mlogloss",
            tree_method="hist",
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        )
    raise ValueError(f"ensemble.py only provides 'rf' and 'xgb', not {model_code!r}")


# Keys are prefixed with "clf__"; at most about 50 combinations per model.
PARAM_GRIDS: dict[str, dict] = {
    # 3 x 2 x 2 = 12 combinations.
    # max_depth None = fully grown trees (RF default); 10/20 limit overfitting.
    # max_features "sqrt" = classification default; 0.5 = more features per split,
    #   useful because many features are correlated (size, luminosity).
    # min_samples_leaf 3 = smoother leaves for the small classes (Stains, Dirtiness).
    "rf": {
        "clf__max_depth": [None, 10, 20],
        "clf__max_features": ["sqrt", 0.5],
        "clf__min_samples_leaf": [1, 3],
    },
    # 3 x 2 x 2 x 2 = 24 combinations.
    # learning_rate and n_estimators are tuned jointly (no early stopping, so that
    # every model is tuned with the same GridSearchCV through evaluate.tune()).
    "xgb": {
        "clf__max_depth": [3, 5, 7],
        "clf__learning_rate": [0.05, 0.1],
        "clf__n_estimators": [200, 400],
        "clf__subsample": [0.8, 1.0],
    },
}


# ===========================================================================
# Helper functions (extra functions, not required by the shared interface; used by notebook 06c)
# ===========================================================================
TREE_MODELS = ["rf", "xgb"]   # models supported by shap.TreeExplainer in this file


def _cv_strat():
    """Random CV splitter, identical to evaluate.get_cv("strat").

    The backup option (a StratifiedKFold set up exactly like get_cv("strat",
    repeats=1)) was only needed while evaluate.py (Member 6) was not finished yet.
    It is no longer used now that evaluate.py is available.
    """
    from src import evaluate
    try:
        return evaluate.get_cv("strat")
    except NotImplementedError:
        from sklearn.model_selection import StratifiedKFold   # backup option (no longer used)
        return StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)


def fit_params(model: str, imbalance: str, y) -> dict:
    """Extra arguments for pipe.fit().

    xgb + cw  -> {"clf__sample_weight": balanced weights}, because build_pipeline()
    deliberately sets no weights for xgb. Any other combination -> {}.
    The weights are computed from the y used for fitting (the training folds),
    not from the whole data set.
    """
    if model == "xgb" and imbalance == "cw":
        from sklearn.utils.class_weight import compute_sample_weight
        return {f"{config.STEP_CLF}__sample_weight": compute_sample_weight("balanced", y)}
    return {}


def fit_full_train(pipe, X, y, model: str, imbalance: str):
    """Train a fresh COPY of pipe on the whole training set, including the class
    weights for xgb + cw. The original pipe is left unchanged. Returns the trained copy.
    """
    from sklearn.base import clone
    fitted = clone(pipe)
    fitted.fit(X, y, **fit_params(model, imbalance, y))
    return fitted


def _check_imp(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure the columns are exactly config.IMP_COLUMNS, in order, with no NaN."""
    df = df[config.IMP_COLUMNS].reset_index(drop=True)
    if df["importance"].isna().any():
        raise ValueError("Importance contains NaN")
    return df


def _imp_frame(features, importance, *, model, scenario, imbalance, method,
               class_name="all") -> pd.DataFrame:
    return _check_imp(pd.DataFrame({
        "model": model, "scenario": scenario, "imbalance": imbalance,
        "method": method, "class_name": class_name,
        "feature": list(features), "importance": np.asarray(importance, dtype=float),
    }))


def default_feature_groups(columns) -> dict[str, list[str]]:
    """Feature groups from config, restricted to the columns present in X.
    Empty groups (e.g. 'context' in scenario B) are dropped.
    """
    cols = list(columns)
    groups = {
        "context": config.CONTEXT_FEATURES,
        "absolute_position": config.ABS_POSITION_FEATURES,
        "physical": config.PHYSICAL_FEATURES,
    }
    groups = {name: [c for c in feats if c in cols] for name, feats in groups.items()}
    return {name: feats for name, feats in groups.items() if feats}


# ===========================================================================
# Permutation importance (all models)
# ===========================================================================
def permutation_importance_cv(pipe, X, y, *, model: str, scenario: str, imbalance: str,
                              n_repeats: int = 10) -> pd.DataFrame:
    """Cross-validated permutation importance on the TRAINING data (the test set is
    never touched).

    For each fold of evaluate.get_cv("strat"): fit on the training folds, shuffle each
    feature in the validation fold, measure the drop in macro-F1, then average over
    the folds. Works for any model.

    Returns a DataFrame with columns config.IMP_COLUMNS, method="perm", class_name="all".

    Note: features are shuffled on their RAW scale (before the scaler), and SMOTE does
    not run at prediction time, so the validation folds never contain synthetic rows.
    importance = mean (over folds) drop in macro-F1. It can be slightly negative for
    features the model does not need.
    """
    from sklearn.base import clone
    from sklearn.inspection import permutation_importance

    X = pd.DataFrame(X)
    y = pd.Series(y)
    per_fold = []
    for i_tr, i_va in _cv_strat().split(X, y):
        X_tr, y_tr = X.iloc[i_tr], y.iloc[i_tr]
        X_va, y_va = X.iloc[i_va], y.iloc[i_va]
        fitted = clone(pipe).fit(X_tr, y_tr, **fit_params(model, imbalance, y_tr))
        r = permutation_importance(fitted, X_va, y_va, scoring=config.PRIMARY_METRIC,
                                   n_repeats=n_repeats, random_state=config.RANDOM_STATE)
        per_fold.append(r.importances_mean)
    return _imp_frame(X.columns, np.mean(per_fold, axis=0), model=model, scenario=scenario,
                      imbalance=imbalance, method="perm")


def group_permutation_importance_cv(pipe, X, y, *, model: str, scenario: str, imbalance: str,
                                    n_repeats: int = 10,
                                    feature_groups: dict[str, list[str]] | None = None
                                    ) -> pd.DataFrame:
    """Cross-validated permutation importance per feature GROUP on the TRAINING data.

    All columns of a group are shuffled TOGETHER (one row permutation for every column
    of the group), so the model cannot "borrow" information from a correlated twin in
    the same group. Question answered: how much does macro-F1 drop when the model can
    no longer use any of the production information?

    feature_groups : {group_name: [feature, ...]}. Defaults to
                     default_feature_groups(X.columns) (context, absolute_position,
                     physical from config).

    Returns a DataFrame with columns config.IMP_COLUMNS, method="perm_group",
    class_name="all", feature = group name.
    """
    from sklearn.base import clone
    from sklearn.metrics import get_scorer

    X = pd.DataFrame(X)
    y = pd.Series(y)
    if feature_groups is None:
        feature_groups = default_feature_groups(X.columns)
    unknown = sorted({c for feats in feature_groups.values() for c in feats} - set(X.columns))
    if unknown:
        raise ValueError(f"Group features not found in X: {unknown}")
    if not feature_groups:
        raise ValueError("No feature group matches the columns of X")

    scorer = get_scorer(config.PRIMARY_METRIC)
    rng = np.random.RandomState(config.RANDOM_STATE)
    drops = {name: [] for name in feature_groups}
    for i_tr, i_va in _cv_strat().split(X, y):
        X_tr, y_tr = X.iloc[i_tr], y.iloc[i_tr]
        X_va, y_va = X.iloc[i_va], y.iloc[i_va]
        fitted = clone(pipe).fit(X_tr, y_tr, **fit_params(model, imbalance, y_tr))
        base = scorer(fitted, X_va, y_va)
        for name, cols in feature_groups.items():
            scores = []
            for _ in range(n_repeats):
                X_perm = X_va.copy()
                idx = rng.permutation(len(X_va))
                X_perm[cols] = X_va[cols].to_numpy()[idx]     # one permutation for all columns
                scores.append(scorer(fitted, X_perm, y_va))
            drops[name].append(base - np.mean(scores))
    return _imp_frame(list(drops), [np.mean(v) for v in drops.values()], model=model,
                      scenario=scenario, imbalance=imbalance, method="perm_group")


# ===========================================================================
# SHAP (rf, xgb)
# ===========================================================================
def _transform_before_clf(pipe, X) -> pd.DataFrame:
    """Pass X through every step before clf EXCEPT the sampler (SMOTE is not used for
    explanation: SHAP is computed on the original rows). Column names are kept.
    """
    Xt = pd.DataFrame(X)
    for _, step in pipe.steps[:-1]:
        if step is None or step == "passthrough" or hasattr(step, "fit_resample"):
            continue
        Xt = pd.DataFrame(step.transform(Xt), columns=Xt.columns, index=Xt.index)
    return Xt


def shap_values_3d(pipe, X, *, model: str):
    """Raw SHAP values of shape (n_rows, n_features, n_classes) for an ALREADY fitted
    rf/xgb pipe (e.g. from fit_full_train). Accepts both the 3-D ndarray format
    (shap 0.46) and the per-class list format (other shap versions).

    Units: rf = probability, xgb (multi:softprob) = log-odds (margin). Do not compare
    rf and xgb magnitudes directly. Compare rankings or shares instead.

    Returns (sv ndarray, Xt DataFrame that was explained).
    """
    import shap

    if model not in TREE_MODELS:
        raise ValueError(f"SHAP TreeExplainer is only available for {TREE_MODELS}, not {model!r}")
    Xt = _transform_before_clf(pipe, X)
    sv = shap.TreeExplainer(pipe.named_steps[config.STEP_CLF]).shap_values(Xt)
    if isinstance(sv, list):                       # old format: list[n_classes] of (n, f)
        sv = np.stack([np.asarray(s) for s in sv], axis=-1)
    sv = np.asarray(sv)
    n_cls = len(config.CLASS_NAMES)
    if sv.shape != (len(Xt), Xt.shape[1], n_cls):
        raise ValueError(f"SHAP shape {sv.shape}, expected {(len(Xt), Xt.shape[1], n_cls)}")
    return sv, Xt


def shap_per_class(pipe, X, *, model: str, scenario: str, imbalance: str) -> pd.DataFrame:
    """shap.TreeExplainer for rf/xgb fitted on the whole training set.

    Summarized as the mean |SHAP| per class per feature.
    Returns a DataFrame with columns config.IMP_COLUMNS, method="shap".

    pipe : pipe ALREADY fitted on the whole training set (use fit_full_train so that
           the xgb + cw sample weights are included). X : ORIGINAL training data (not
           SMOTE output). No class_name="all" rows: the average over classes is
           computed in notebook 06d.
    """
    sv, Xt = shap_values_3d(pipe, X, model=model)
    return shap_summary(sv, Xt.columns, model=model, scenario=scenario, imbalance=imbalance)


def shap_summary(sv: np.ndarray, columns, *, model: str, scenario: str,
                 imbalance: str) -> pd.DataFrame:
    """Summarize raw SHAP values (n, f, n_classes) from shap_values_3d() as the mean
    |SHAP| per class per feature (same format as shap_per_class). Used in 06c so that
    the slow RF SHAP values are not computed twice for the tables and the plots.
    """
    mean_abs = np.abs(sv).mean(axis=0)              # (n_features, n_classes)
    parts = [
        _imp_frame(columns, mean_abs[:, k], model=model, scenario=scenario,
                   imbalance=imbalance, method="shap", class_name=cls)
        for k, cls in enumerate(config.CLASS_NAMES)
    ]
    return _check_imp(pd.concat(parts, ignore_index=True))


def shap_group_share(df_shap: pd.DataFrame,
                     feature_groups: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """Share of mean |SHAP| per feature group for each class (each row sums to 1).

    df_shap : output of shap_per_class/shap_summary for ONE model-scenario-imbalance.
    Returns a DataFrame with index = class_name (order of config.CLASS_NAMES) and one
    column per group. Shares are computed from mean |SHAP|, so the different units of
    rf (probability) and xgb (log-odds) do not matter: proportions are compared, not
    magnitudes.
    """
    if feature_groups is None:
        feature_groups = default_feature_groups(df_shap["feature"].unique())
    lookup = {f: g for g, feats in feature_groups.items() for f in feats}
    d = df_shap.assign(group=df_shap["feature"].map(lookup).fillna("other"))
    tab = d.pivot_table(index="class_name", columns="group", values="importance", aggfunc="sum")
    tab = tab.div(tab.sum(axis=1), axis=0)
    cols = [g for g in feature_groups if g in tab.columns] + \
           [c for c in tab.columns if c not in feature_groups]
    return tab.reindex(index=config.CLASS_NAMES, columns=cols)


def mdi_importance(pipe, *, model: str, scenario: str, imbalance: str) -> pd.DataFrame:
    """MDI (mean decrease in impurity) of an ALREADY fitted RandomForest.

    Note: MDI is measured on the data the model was trained on, and it favors features
    with many different values. Features with only a few values, such as steel type
    (2 values) and plate thickness (24 values), therefore tend to look less important
    than they are. Use it only as a comparison for permutation importance and SHAP.
    Returns a DataFrame with columns config.IMP_COLUMNS, method="mdi", class_name="all".
    """
    if model != "rf":
        raise ValueError("mdi_importance is only available for rf")
    clf = pipe.named_steps[config.STEP_CLF]
    cols = getattr(clf, "feature_names_in_", None)
    if cols is None:
        raise ValueError("Pipe was not fitted on a DataFrame (feature names are not available)")
    return _imp_frame(cols, clf.feature_importances_, model=model, scenario=scenario,
                      imbalance=imbalance, method="mdi")


def shap_direction(pipe, X, *, model: str, scenario: str, imbalance: str,
                   sv: np.ndarray | None = None) -> pd.DataFrame:
    """DIRECTION of each feature's effect per class: Spearman correlation between the
    feature values and their SHAP values. Positive = high values push toward the
    class. Negative = low values push toward it (e.g. Stains: small area -> higher
    Stains SHAP -> negative rho).

    sv : SHAP values from shap_values_3d() if already computed (avoids recomputing).
    Returns a DataFrame with columns config.IMP_COLUMNS, method="shap_dir",
    importance = rho (0 when the feature or its SHAP values are constant).
    """
    from scipy.stats import spearmanr

    if sv is None:
        sv, Xt = shap_values_3d(pipe, X, model=model)
    else:
        Xt = _transform_before_clf(pipe, X)
    parts = []
    for k, cls in enumerate(config.CLASS_NAMES):
        rho = []
        for j, col in enumerate(Xt.columns):
            x, s = Xt[col].to_numpy(), sv[:, j, k]
            rho.append(0.0 if np.std(x) == 0 or np.std(s) == 0 else spearmanr(x, s)[0])
        parts.append(_imp_frame(Xt.columns, rho, model=model, scenario=scenario,
                                imbalance=imbalance, method="shap_dir", class_name=cls))
    return _check_imp(pd.concat(parts, ignore_index=True))


# ===========================================================================
# Saving
# ===========================================================================
def save_importance(df: pd.DataFrame):
    """Save an importance table to config.RESULTS_TABLES / config.IMP_PATTERN.

    model/scenario/imbalance/method are taken from the columns of df (each must hold a
    single value). Example: imp_perm_group_rf_A_none.csv. Returns the file path.
    """
    df = _check_imp(df)
    meta = {}
    for col in ["model", "scenario", "imbalance", "method"]:
        vals = df[col].unique()
        if len(vals) != 1:
            raise ValueError(f"Column {col!r} must hold a single value, found {list(vals)}")
        meta[col] = vals[0]
    config.RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    path = config.RESULTS_TABLES / config.IMP_PATTERN.format(**meta)
    df.to_csv(path, index=False)
    return path