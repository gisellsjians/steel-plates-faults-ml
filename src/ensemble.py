"""
Pemilik: Anggota 5. Model rf & xgb, permutation importance (untuk semua model),
dan SHAP. Anggota lain hanya MEMANGGIL fungsi di sini, tidak mengedit.
"""
import pandas as pd

from src import config


def get_model(model_code: str):
    """"rf"  -> RandomForestClassifier(n_estimators=500, random_state=config.RANDOM_STATE, n_jobs=-1)
    "xgb" -> XGBClassifier(objective="multi:softprob", eval_metric="mlogloss",
                           tree_method="hist", random_state=config.RANDOM_STATE, n_jobs=-1)
    Kode lain -> ValueError.
    """
    raise NotImplementedError


# Kunci berprefix "clf__"; maksimal sekitar 50 kombinasi per model.
PARAM_GRIDS: dict[str, dict] = {
    "rf": {},   # usulan: clf__max_depth = [None, 10, 20], clf__max_features = ["sqrt", 0.5],
                #         clf__min_samples_leaf = [1, 3]
    "xgb": {},  # usulan: clf__max_depth = [3, 5, 7], clf__learning_rate = [0.05, 0.1],
                #         clf__n_estimators = [200, 400], clf__subsample = [0.8, 1.0]
}


def permutation_importance_cv(pipe, X, y, *, model: str, scenario: str, imbalance: str,
                              n_repeats: int = 10) -> pd.DataFrame:
    """Permutation importance berbasis CV pada data TRAIN (tidak menyentuh test).

    Untuk setiap fold dari evaluate.get_cv("strat"): latih di fold training,
    acak tiap fitur di fold validasi, ukur penurunan Macro-F1, lalu rata-ratakan.
    Bisa dipakai untuk model apa pun.

    Returns DataFrame dengan kolom config.IMP_COLUMNS, method="perm", class_name="all".
    """
    raise NotImplementedError


def shap_per_class(pipe, X, *, model: str, scenario: str, imbalance: str) -> pd.DataFrame:
    """shap.TreeExplainer untuk rf/xgb yang sudah dilatih pada seluruh data train.

    Ringkas menjadi rata-rata |SHAP| per kelas per fitur.
    Returns DataFrame dengan kolom config.IMP_COLUMNS, method="shap".
    """
    raise NotImplementedError
