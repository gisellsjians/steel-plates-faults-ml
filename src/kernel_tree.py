"""
Pemilik: Anggota 4. Model svm & dt beserta interpretasinya.
Anggota lain hanya MEMANGGIL fungsi di sini, tidak mengedit.
"""
from __future__ import annotations

import pandas as pd
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, export_text

from src import config


def get_model(model_code: str):
    """"svm" -> SVC(kernel="rbf", probability=True, random_state=config.RANDOM_STATE)
    "dt"  -> DecisionTreeClassifier(random_state=config.RANDOM_STATE)
    Kode lain -> ValueError. probability=True wajib untuk ROC-AUC.
    """
    if model_code == "svm":
        return SVC(kernel="rbf", probability=True, random_state=config.RANDOM_STATE)
    if model_code == "dt":
        return DecisionTreeClassifier(random_state=config.RANDOM_STATE)
    raise ValueError(f"Model {model_code!r} tidak dikenal di kernel_tree.py. Gunakan 'svm' atau 'dt'.")


# Kunci berprefix "clf__"; maksimal sekitar 50 kombinasi per model.
PARAM_GRIDS: dict[str, dict] = {
    "svm": {                                   # 4 x 4 = 16 kombinasi
        "clf__C": [0.1, 1, 10, 100],
        "clf__gamma": ["scale", 0.01, 0.1, 1],
    },
    "dt": {                                    # 5 x 3 x 2 = 30 kombinasi
        "clf__max_depth": [3, 5, 8, 12, None],
        "clf__min_samples_leaf": [1, 5, 10],
        "clf__criterion": ["gini", "entropy"],
    },
}


def dt_rules(pipe, feature_names, max_depth: int | None = None) -> str:
    """Teks aturan if-then dari sklearn.tree.export_text (step "clf")."""
    clf = pipe.named_steps[config.STEP_CLF]
    kwargs = {} if max_depth is None else {"max_depth": max_depth}
    return export_text(clf, feature_names=list(feature_names), **kwargs)


def dt_importance(pipe, feature_names, *, scenario: str, imbalance: str) -> pd.DataFrame:
    """feature_importances_ Decision Tree.

    Returns DataFrame dengan kolom config.IMP_COLUMNS, method="mdi", class_name="all".
    """
    clf = pipe.named_steps[config.STEP_CLF]
    feature_names = list(feature_names)
    if len(feature_names) != len(clf.feature_importances_):
        raise ValueError("Jumlah feature_names tidak sama dengan jumlah fitur yang dipakai model.")
    return pd.DataFrame({
        "model": "dt",
        "scenario": scenario,
        "imbalance": imbalance,
        "method": "mdi",
        "class_name": "all",
        "feature": feature_names,
        "importance": clf.feature_importances_,
    }, columns=config.IMP_COLUMNS)
