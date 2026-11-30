"""
Pemilik: Anggota 3. Model lr & knn beserta interpretasinya.
Anggota lain hanya MEMANGGIL fungsi di sini, tidak mengedit.
"""
import pandas as pd

from src import config


def get_model(model_code: str):
    """"lr"  -> LogisticRegression(max_iter=5000)
    "knn" -> KNeighborsClassifier()
    Kode lain -> ValueError.
    """
    raise NotImplementedError


# Kunci berprefix "clf__"; maksimal sekitar 50 kombinasi per model.
PARAM_GRIDS: dict[str, dict] = {
    "lr": {},   # usulan: clf__C = [0.01, 0.1, 1, 10, 100]
    "knn": {},  # usulan: clf__n_neighbors = [3, 5, 7, 9, 11, 15], clf__weights = ["uniform", "distance"]
}


def lr_coefficients(pipe, feature_names, *, scenario: str, imbalance: str) -> pd.DataFrame:
    """Koefisien LR (step "clf") per kelas per fitur.

    Returns DataFrame dengan kolom config.IMP_COLUMNS, method="coef".
    Karena fitur di-RobustScaler, satu unit koefisien = perubahan satu IQR fitur.
    """
    raise NotImplementedError
