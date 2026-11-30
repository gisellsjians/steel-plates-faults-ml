"""
Pemilik: Anggota 1. Anggota lain hanya MEMANGGIL fungsi di sini, tidak mengedit.
"""
from src import config


def build_pipeline(model_code: str, imbalance: str = "none", params: dict | None = None):
    """Membangun imblearn Pipeline dengan tiga step bernama tetap:

        (config.STEP_SCALER,  RobustScaler()  untuk lr/knn/svm, selain itu "passthrough")
        (config.STEP_SAMPLER, SMOTE(random_state=config.RANDOM_STATE) jika imbalance="smote",
                              selain itu "passthrough")
        (config.STEP_CLF,     models.get_model(model_code))

    imbalance="cw" -> set class_weight="balanced" pada model yang mendukung
    (lr, svm, dt, rf). Untuk xgb, bobot diberikan lewat sample_weight saat fit
    (ditangani evaluate.py). Kombinasi di config.INVALID_COMBOS -> ValueError.

    params : dict hyperparameter berprefix "clf__" (hasil tuning), opsional.

    SMOTE berada di dalam pipeline sehingga hanya diterapkan pada fold training
    dan tidak pernah menyentuh data validasi atau test.
    """
    raise NotImplementedError
