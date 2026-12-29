"""
src/pipeline.py — Model x imbalance pipelines (scaler, sampler, classifier).

Owner: Member 1. Other members only CALL the functions here and do not edit them.
Function names, parameters, and output formats are a contract; do not change them without discussion.
"""
from __future__ import annotations

import copy
import importlib

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src import config

# Models that support class_weight="balanced" through an estimator parameter
CLASS_WEIGHT_MODELS = ["lr", "svm", "dt", "rf"]


def _check_model_code(model_code: str) -> None:
    if model_code not in config.MODELS:
        raise ValueError(f"Unknown model code {model_code!r}. Options: {config.MODELS}")


def _owner_module(model_code: str):
    """Import the modelling file only when it is needed (lazy import), so that
    pipeline.py can be imported even if another member's file is not finished."""
    _check_model_code(model_code)
    module_name = config.MODEL_OWNER_MODULE[model_code]
    return importlib.import_module(f"src.{module_name}")


def get_model(model_code: str):
    """Bridge to the modelling files: returns the estimator from linear.py,
    kernel_tree.py, or ensemble.py according to config.MODEL_OWNER_MODULE.
    Member 1 only imports it; each model is written by its own owner.
    """
    return _owner_module(model_code).get_model(model_code)


def get_param_grid(model_code: str) -> dict:
    """The same bridge for PARAM_GRIDS[model_code] in the modelling file."""
    grids = _owner_module(model_code).PARAM_GRIDS
    if model_code not in grids:
        raise KeyError(f"PARAM_GRIDS in src/{config.MODEL_OWNER_MODULE[model_code]}.py "
                       f"has no key {model_code!r} yet")
    grid = copy.deepcopy(grids[model_code])   # a copy, so the original grid is not changed
    bad = [k for k in grid if not k.startswith(f"{config.STEP_CLF}__")]
    if bad:
        raise ValueError(f"Grid keys must start with '{config.STEP_CLF}__': {bad}")
    return grid


def build_pipeline(model_code: str, imbalance: str = "none", params: dict | None = None):
    """Build an imblearn Pipeline with three steps that have fixed names:

        (config.STEP_SCALER,  RobustScaler() for lr/knn/svm, otherwise "passthrough")
        (config.STEP_SAMPLER, SMOTE(random_state=config.RANDOM_STATE) if imbalance="smote",
                              otherwise "passthrough")
        (config.STEP_CLF,     get_model(model_code))

    imbalance="cw" -> set class_weight="balanced" for lr, svm, dt, rf.
    For xgb, the weights are passed as sample_weight at fit time (handled by evaluate.py).
    Combinations in config.INVALID_COMBOS -> ValueError.

    params : optional dict of hyperparameters with the "clf__" prefix (tuning result).
    """
    _check_model_code(model_code)
    if imbalance not in config.IMBALANCE:
        raise ValueError(f"Unknown imbalance strategy {imbalance!r}. Options: {config.IMBALANCE}")
    if (model_code, imbalance) in config.INVALID_COMBOS:
        raise ValueError(f"The combination {model_code} + {imbalance} is not valid (see config.INVALID_COMBOS)")

    scaler = RobustScaler() if model_code in config.SCALED_MODELS else "passthrough"
    sampler = SMOTE(random_state=config.RANDOM_STATE) if imbalance == "smote" else "passthrough"
    clf = get_model(model_code)

    pipe = Pipeline([
        (config.STEP_SCALER, scaler),
        (config.STEP_SAMPLER, sampler),
        (config.STEP_CLF, clf),
    ])

    if imbalance == "cw" and model_code in CLASS_WEIGHT_MODELS:
        pipe.set_params(**{f"{config.STEP_CLF}__class_weight": "balanced"})
    # xgb + cw: the pipeline is left unchanged on purpose; evaluate.py passes sample_weight at fit time

    if params:
        bad = [k for k in params if not k.startswith(f"{config.STEP_CLF}__")]
        if bad:
            raise ValueError(f"Keys in params must start with '{config.STEP_CLF}__': {bad}")
        pipe.set_params(**params)
    return pipe
