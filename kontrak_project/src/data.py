"""
Pemilik: Anggota 1. Anggota lain hanya MEMANGGIL fungsi di sini, tidak mengedit.
Nama fungsi, parameter, dan bentuk output adalah kontrak; jangan diubah tanpa diskusi.
"""
import pandas as pd

from src import config


def load_raw() -> pd.DataFrame:
    """Membaca data asli UCI.

    Returns
    -------
    DataFrame 1941 baris berisi 27 fitur asli (nama dari Faults27x7_var),
    kolom config.TARGET_COL (int 0-6) dan config.TARGET_NAME_COL (nama kelas).
    Ketujuh kolom one-hot cacat TIDAK ikut dikembalikan.
    """
    raise NotImplementedError


def make_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Membuat stratified train-test split dan menyimpannya.

    HANYA dijalankan sekali oleh Anggota 1 (notebook 01). Hasil disimpan ke
    config.TRAIN_FILE dan config.TEST_FILE, lalu di-commit ke GitHub.
    Memakai config.TEST_SIZE dan config.RANDOM_STATE, stratify pada target.

    Returns
    -------
    (train_df, test_df) dengan kolom sama seperti load_raw().
    """
    raise NotImplementedError


def load_split(scenario: str = "A"):
    """Membaca train/test yang sudah disimpan, dengan fitur sesuai skenario.

    Parameters
    ----------
    scenario : "A", "B", "C", atau "D" (lihat config.SCENARIOS)

    Returns
    -------
    X_train, X_test : DataFrame, kolom = features.get_features(scenario)
    y_train, y_test : Series int 0-6
    """
    raise NotImplementedError


def load_groups() -> pd.Series:
    """Label grup produksi untuk baris data TRAIN (index sejajar dengan X_train).

    Dipakai sebagai argumen groups pada StratifiedGroupKFold. Tersedia untuk
    skenario apa pun, termasuk B yang tidak memuat kolom konteks.
    """
    raise NotImplementedError
