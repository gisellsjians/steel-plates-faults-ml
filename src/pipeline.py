"""
Pemilik: Anggota 1. Anggota lain hanya MEMANGGIL fungsi di sini, tidak mengedit.
"""
from __future__ import annotations

import copy
import importlib

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src import config

# Model yang mendukung class_weight="balanced" lewat parameter estimator
CLASS_WEIGHT_MODELS = ["lr", "svm", "dt", "rf"]


def _check_model_code(model_code: str) -> None:
    if model_code not in config.MODELS:
        raise ValueError(f"Kode model {model_code!r} tidak dikenal. Pilihan: {config.MODELS}")


def _owner_module(model_code: str):
    """Impor file pemodel saat dibutuhkan saja (lazy import), supaya pipeline.py
    tetap bisa diimpor walaupun file anggota lain belum selesai."""
    _check_model_code(model_code)
    module_name = config.MODEL_OWNER_MODULE[model_code]
    return importlib.import_module(f"src.{module_name}")


def get_model(model_code: str):
    """Penghubung ke file pemodel: mengambil estimator dari linear.py,
    kernel_tree.py, atau ensemble.py sesuai config.MODEL_OWNER_MODULE.
    Anggota 1 hanya mengimpor; isi modelnya ditulis pemodel masing-masing.
    """
    return _owner_module(model_code).get_model(model_code)


def get_param_grid(model_code: str) -> dict:
    """Penghubung yang sama untuk PARAM_GRIDS[model_code] di file pemodel."""
    grids = _owner_module(model_code).PARAM_GRIDS
    if model_code not in grids:
        raise KeyError(f"PARAM_GRIDS di src/{config.MODEL_OWNER_MODULE[model_code]}.py "
                       f"belum memuat kunci {model_code!r}")
    grid = copy.deepcopy(grids[model_code])   # salinan, agar grid asli tidak ikut berubah
    bad = [k for k in grid if not k.startswith(f"{config.STEP_CLF}__")]
    if bad:
        raise ValueError(f"Kunci grid harus berprefix '{config.STEP_CLF}__': {bad}")
    return grid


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
    _check_model_code(model_code)
    if imbalance not in config.IMBALANCE:
        raise ValueError(f"Strategi imbalance {imbalance!r} tidak dikenal. Pilihan: {config.IMBALANCE}")
    if (model_code, imbalance) in config.INVALID_COMBOS:
        raise ValueError(f"Kombinasi {model_code} + {imbalance} tidak valid (lihat config.INVALID_COMBOS)")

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
    # xgb + cw: pipeline sengaja tidak diubah; evaluate.py memberi sample_weight saat fit

    if params:
        bad = [k for k in params if not k.startswith(f"{config.STEP_CLF}__")]
        if bad:
            raise ValueError(f"Kunci params harus berprefix '{config.STEP_CLF}__': {bad}")
        pipe.set_params(**params)
    return pipe
