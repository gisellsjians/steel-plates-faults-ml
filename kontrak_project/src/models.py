"""
Pemilik per bagian: lr & knn -> Anggota 3, svm & dt -> Anggota 4, rf & xgb -> Anggota 5.
Masing-masing hanya mengedit bagian modelnya sendiri.
"""
from src import config


def get_model(model_code: str):
    """Estimator scikit-learn/XGBoost dengan pengaturan dasar untuk kode di config.MODELS.

    Ketentuan wajib:
    - random_state=config.RANDOM_STATE untuk model yang punya parameter ini
    - svm: probability=True (diperlukan untuk ROC-AUC)
    - xgb: objective="multi:softprob", eval_metric="mlogloss"
    """
    raise NotImplementedError


# Ruang hyperparameter per model, semua kunci berprefix "clf__".
# Agar adil antar model, usahakan maksimal sekitar 50 kombinasi per model.
PARAM_GRIDS: dict[str, dict] = {
    "lr": {},   # Anggota 3
    "knn": {},  # Anggota 3
    "svm": {},  # Anggota 4
    "dt": {},   # Anggota 4
    "rf": {},   # Anggota 5
    "xgb": {},  # Anggota 5
}
