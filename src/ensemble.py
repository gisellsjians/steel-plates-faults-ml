"""
Pemilik: Anggota 5. Model rf & xgb, permutation importance (untuk semua model),
dan SHAP. Anggota lain hanya MEMANGGIL fungsi di sini, tidak mengedit.
"""
from __future__ import annotations

import pandas as pd

from src import config


def get_model(model_code: str):
    """"rf"  -> RandomForestClassifier(n_estimators=500, random_state=config.RANDOM_STATE, n_jobs=-1)
    "xgb" -> XGBClassifier(objective="multi:softprob", eval_metric="mlogloss",
                           tree_method="hist", random_state=config.RANDOM_STATE, n_jobs=-1)
    Kode lain -> ValueError.
    """
    # Impor di dalam fungsi: xgboost hanya dimuat saat dibutuhkan, sehingga
    # masalah libomp di Mac tidak menggagalkan `import src.ensemble` untuk rf.
    # Setiap panggilan membuat objek BARU (tidak ada estimator bersama antar pipeline).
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
    raise ValueError(f"ensemble.py hanya menyediakan 'rf' dan 'xgb', bukan {model_code!r}")


# Kunci berprefix "clf__"; maksimal sekitar 50 kombinasi per model.
PARAM_GRIDS: dict[str, dict] = {
    # 3 x 2 x 2 = 12 kombinasi.
    # max_depth None = pohon penuh (default RF); 10/20 membatasi overfitting.
    # max_features "sqrt" = default klasifikasi; 0.5 = lebih banyak fitur per split,
    #   berguna karena banyak fitur saling berkorelasi (ukuran, luminositas).
    # min_samples_leaf 3 = daun lebih halus untuk kelas kecil (Stains, Dirtiness).
    "rf": {
        "clf__max_depth": [None, 10, 20],
        "clf__max_features": ["sqrt", 0.5],
        "clf__min_samples_leaf": [1, 3],
    },
    # 3 x 2 x 2 x 2 = 24 kombinasi.
    # learning_rate dan n_estimators dituning bersama (tanpa early stopping, agar
    # semua model di-tuning dengan GridSearchCV yang sama lewat evaluate.tune()).
    "xgb": {
        "clf__max_depth": [3, 5, 7],
        "clf__learning_rate": [0.05, 0.1],
        "clf__n_estimators": [200, 400],
        "clf__subsample": [0.8, 1.0],
    },
}


def permutation_importance_cv(pipe, X, y, *, model: str, scenario: str, imbalance: str,
                              n_repeats: int = 10) -> pd.DataFrame:
    """Permutation importance berbasis CV pada data TRAIN (tidak menyentuh test).

    Untuk setiap fold dari evaluate.get_cv("strat"): latih di fold training,
    acak tiap fitur di fold validasi, ukur penurunan Macro-F1, lalu rata-ratakan.
    Bisa dipakai untuk model apa pun.

    Returns DataFrame dengan kolom config.IMP_COLUMNS, method="perm", class_name="all".
    """
    raise NotImplementedError  # diisi di CP2


def shap_per_class(pipe, X, *, model: str, scenario: str, imbalance: str) -> pd.DataFrame:
    """shap.TreeExplainer untuk rf/xgb yang sudah dilatih pada seluruh data train.

    Ringkas menjadi rata-rata |SHAP| per kelas per fitur.
    Returns DataFrame dengan kolom config.IMP_COLUMNS, method="shap".
    """
    raise NotImplementedError  # diisi di CP2