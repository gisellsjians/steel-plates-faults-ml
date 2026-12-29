"""
src/dev_stubs.py — TEMPORARY helper for testing the pipeline before
linear.py / kernel_tree.py / ensemble.py are finished.

Owner: Member 1.

The fallback models here mirror the defaults written in the contract docstring
of each modelling file. They are used only in notebook 03 (foundation test)
and must NOT be used for results that go into the report.

Example:
    from src import dev_stubs, pipeline
    with dev_stubs.use_stub_models():
        pipe = pipeline.build_pipeline("svm", "smote")
"""
from __future__ import annotations

from contextlib import contextmanager

from src import config
from src import pipeline

# A modelling file counts as "not ready" if it still raises NotImplementedError or fails
# to import (e.g. TypeError because the annotation `int | None` is evaluated on Python 3.9).
_NOT_READY = (NotImplementedError, ImportError, TypeError, SyntaxError)


def stub_get_model(model_code: str):
    """Default estimator, as described in the contract docstring of the modelling file."""
    if model_code == "lr":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(max_iter=5000)
    if model_code == "knn":
        from sklearn.neighbors import KNeighborsClassifier
        return KNeighborsClassifier()
    if model_code == "svm":
        from sklearn.svm import SVC
        return SVC(kernel="rbf", probability=True, random_state=config.RANDOM_STATE)
    if model_code == "dt":
        from sklearn.tree import DecisionTreeClassifier
        return DecisionTreeClassifier(random_state=config.RANDOM_STATE)
    if model_code == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=500, random_state=config.RANDOM_STATE, n_jobs=-1)
    if model_code == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(objective="multi:softprob", eval_metric="mlogloss",
                             tree_method="hist", random_state=config.RANDOM_STATE, n_jobs=-1)
    raise ValueError(f"Unknown model code {model_code!r}")


def model_source(model_code: str) -> str:
    """'real' if the modelling file already returns a model, 'stub' if not."""
    try:
        # Go straight to the modelling file, not through pipeline.get_model, which may be patched
        pipeline._owner_module(model_code).get_model(model_code)
        return "real"
    except _NOT_READY as e:
        return "stub" if isinstance(e, NotImplementedError) else f"stub ({type(e).__name__} on import)"


@contextmanager
def use_stub_models():
    """Inside the `with` block, pipeline.get_model uses the real model when it exists
    and the fallback model when the modelling file is not ready yet."""
    original = pipeline.get_model

    def patched(model_code: str):
        try:
            return original(model_code)
        except _NOT_READY:
            return stub_get_model(model_code)

    pipeline.get_model = patched
    try:
        yield
    finally:
        pipeline.get_model = original
