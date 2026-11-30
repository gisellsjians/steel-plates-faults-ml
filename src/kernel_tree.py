"""
Pemilik: Anggota 4. Model svm & dt beserta interpretasinya.
Anggota lain hanya MEMANGGIL fungsi di sini, tidak mengedit.
"""
import pandas as pd

from src import config


def get_model(model_code: str):
    """"svm" -> SVC(kernel="rbf", probability=True, random_state=config.RANDOM_STATE)
    "dt"  -> DecisionTreeClassifier(random_state=config.RANDOM_STATE)
    Kode lain -> ValueError. probability=True wajib untuk ROC-AUC.
    """
    raise NotImplementedError


# Kunci berprefix "clf__"; maksimal sekitar 50 kombinasi per model.
PARAM_GRIDS: dict[str, dict] = {
    "svm": {},  # usulan: clf__C = [0.1, 1, 10, 100], clf__gamma = ["scale", 0.01, 0.1, 1]
    "dt": {},   # usulan: clf__max_depth = [3, 5, 8, 12, None], clf__min_samples_leaf = [1, 5, 10],
                #         clf__criterion = ["gini", "entropy"]
}


def dt_rules(pipe, feature_names, max_depth: int | None = None) -> str:
    """Teks aturan if-then dari sklearn.tree.export_text (step "clf")."""
    raise NotImplementedError


def dt_importance(pipe, feature_names, *, scenario: str, imbalance: str) -> pd.DataFrame:
    """feature_importances_ Decision Tree.

    Returns DataFrame dengan kolom config.IMP_COLUMNS, method="mdi", class_name="all".
    """
    raise NotImplementedError
