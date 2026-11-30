"""
Pemilik: Anggota 1. Anggota lain hanya MEMANGGIL fungsi di sini, tidak mengedit.
"""
from src import config


def get_model(model_code: str):
    """Penghubung ke file pemodel: mengambil estimator dari linear.py,
    kernel_tree.py, atau ensemble.py sesuai config.MODEL_OWNER_MODULE.
    Anggota 1 hanya mengimpor; isi modelnya ditulis pemodel masing-masing.
    """
    raise NotImplementedError


def get_param_grid(model_code: str) -> dict:
    """Penghubung yang sama untuk PARAM_GRIDS[model_code] di file pemodel."""
    raise NotImplementedError


def build_pipeline(model_code: str, imbalance: str = "none", params: dict | None = None):
    """Membangun imblearn Pipeline dengan tiga step bernama tetap:

        (config.STEP_SCALER,  RobustScaler()  untuk lr/knn/svm, selain itu "passthrough")
        (config.STEP_SAMPLER, SMOTE(random_state=config.RANDOM_STATE) jika imbalance="smote",
                              selain itu "passthrough")
        (config.STEP_CLF,     get_model(model_code))

    imbalance="cw" -> set class_weight="balanced" pada lr, svm, dt, rf.
    Untuk xgb, bobot diberikan lewat sample_weight saat fit (ditangani evaluate.py).
    Kombinasi di config.INVALID_COMBOS -> ValueError.

    params : dict hyperparameter berprefix "clf__" (hasil tuning), opsional.
    """
    raise NotImplementedError
