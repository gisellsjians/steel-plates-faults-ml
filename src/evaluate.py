"""
Pemilik: Anggota 6. Anggota lain hanya MEMANGGIL fungsi di sini, tidak mengedit.
Semua tabel hasil WAJIB dibuat lewat fungsi ini agar formatnya seragam.
"""
import pandas as pd

from src import config


def get_cv(cv_type: str = "strat", repeats: int = 1):
    """Splitter cross-validation.

    "strat" -> StratifiedKFold(config.CV_FOLDS, shuffle=True) jika repeats=1,
               RepeatedStratifiedKFold(config.CV_FOLDS, repeats) jika repeats>1
    "group" -> StratifiedGroupKFold(config.CV_FOLDS, shuffle=True)
    Semua memakai random_state=config.RANDOM_STATE.
    Untuk tuning (GridSearchCV) gunakan get_cv("strat", repeats=1).
    """
    raise NotImplementedError


def tune(pipe, param_grid: dict, X, y, *, model: str, scenario: str, imbalance: str):
    """Hyperparameter tuning yang sama untuk semua model.

    GridSearchCV(pipe, param_grid, scoring=config.PRIMARY_METRIC, cv=get_cv("strat"), n_jobs=-1).
    Parameter terbaik disimpan ke config.RESULTS_TABLES / config.PARAMS_PATTERN.
    Untuk xgb + cw, sample_weight seimbang diberikan saat fit.

    Returns
    -------
    (best_params dict berprefix "clf__", DataFrame cv_results_)
    """
    raise NotImplementedError


def compute_metrics(y_true, y_pred, y_proba) -> tuple[dict, pd.DataFrame]:
    """Menghitung config.METRICS dan metrik per kelas.

    Returns
    -------
    (dict metrik keseluruhan, DataFrame per kelas dengan kolom
     class_name, precision, recall, f1, support)
    """
    raise NotImplementedError


def evaluate_cv(pipe, X, y, *, model: str, scenario: str, imbalance: str,
                cv_type: str = "strat", repeats: int = config.CV_REPEATS,
                groups=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluasi CV untuk satu konfigurasi yang SUDAH di-tuning.

    - cv_type="group" wajib diberi groups=data.load_groups()
    - imbalance="cw" pada xgb -> sample_weight seimbang diberikan saat fit
    - Data test TIDAK boleh dimasukkan ke fungsi ini

    Returns
    -------
    (df skor per fold dengan kolom config.RESULT_COLUMNS,
     df skor per kelas dengan kolom config.CLASS_RESULT_COLUMNS), split="cv"
    """
    raise NotImplementedError


def evaluate_test(pipe, X_train, y_train, X_test, y_test, *,
                  model: str, scenario: str, imbalance: str):
    """Melatih ulang pada seluruh data train lalu menguji SEKALI pada data test.

    Hanya dijalankan oleh Anggota 6 di notebook 05.

    Returns
    -------
    (df skor dengan config.RESULT_COLUMNS, df per kelas dengan
     config.CLASS_RESULT_COLUMNS, y_pred), split="test", repeat=0, fold=0
    """
    raise NotImplementedError


def save_results(df: pd.DataFrame, kind: str):
    """Menyimpan tabel ke config.RESULTS_TABLES dengan nama sesuai pola di config.

    kind : "cv", "cvclass", "test", atau "testclass".
    Nilai model/scenario/imbalance/cv_type diambil dari kolom df.
    Returns path file yang disimpan.
    """
    raise NotImplementedError
