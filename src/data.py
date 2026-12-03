"""
Pemilik: Anggota 1. Anggota lain hanya MEMANGGIL fungsi di sini, tidak mengedit.
Nama fungsi, parameter, dan bentuk output adalah kontrak; jangan diubah tanpa diskusi.
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config
from src import features

# Ukuran yang diharapkan dari dataset UCI (dipakai sebagai pengecekan)
N_ROWS = 1941
N_RAW_COLUMNS = 34          # 27 fitur + 7 kolom one-hot cacat
N_FEATURES = 27


def _read_column_names() -> list[str]:
    """Baca 34 nama kolom dari Faults27x7_var (satu nama per baris)."""
    text = config.RAW_NAMES_FILE.read_text(encoding="utf-8")
    names = [line.strip() for line in text.splitlines()]   # strip() juga membuang "\r"
    names = [n for n in names if n]                          # buang baris kosong
    # Beberapa salinan dataset (mis. Kaggle) menulis "K_Scratch"; samakan dengan UCI
    names = ["K_Scatch" if n == "K_Scratch" else n for n in names]
    if len(names) != N_RAW_COLUMNS:
        raise ValueError(f"Faults27x7_var berisi {len(names)} nama, seharusnya {N_RAW_COLUMNS}")
    if len(set(names)) != len(names):
        raise ValueError("Ada nama kolom ganda di Faults27x7_var")
    return names


def load_raw() -> pd.DataFrame:
    """Membaca data asli UCI.

    Returns
    -------
    DataFrame 1941 baris berisi 27 fitur asli (nama dari Faults27x7_var),
    kolom config.TARGET_COL (int 0-6) dan config.TARGET_NAME_COL (nama kelas).
    Ketujuh kolom one-hot cacat TIDAK ikut dikembalikan.
    """
    names = _read_column_names()
    raw = pd.read_csv(config.RAW_DATA_FILE, sep=r"\s+", header=None, names=names)

    if raw.shape != (N_ROWS, N_RAW_COLUMNS):
        raise ValueError(f"Bentuk Faults.NNA {raw.shape}, seharusnya ({N_ROWS}, {N_RAW_COLUMNS})")
    missing_cls = [c for c in config.CLASS_NAMES if c not in raw.columns]
    if missing_cls:
        raise ValueError(f"Kolom kelas tidak ditemukan: {missing_cls}")

    onehot = raw[config.CLASS_NAMES]
    if not onehot.isin([0, 1]).all().all():
        raise ValueError("Kolom one-hot cacat berisi nilai selain 0/1")
    n_labels = onehot.sum(axis=1)
    if not (n_labels == 1).all():
        bad = n_labels[n_labels != 1]
        raise ValueError(f"{len(bad)} baris tidak punya tepat satu label, contoh index: {list(bad.index[:5])}")

    feature_cols = [c for c in names if c not in config.CLASS_NAMES]
    assert len(feature_cols) == N_FEATURES, f"Jumlah fitur {len(feature_cols)}, seharusnya {N_FEATURES}"

    df = raw[feature_cols].copy()
    # Urutan kelas = urutan config.CLASS_NAMES (urutan kolom asli UCI), jadi argmax -> 0..6
    df[config.TARGET_COL] = onehot.to_numpy().argmax(axis=1).astype(int)
    df[config.TARGET_NAME_COL] = df[config.TARGET_COL].map(dict(enumerate(config.CLASS_NAMES)))

    # Pengecekan akhir
    assert df[config.TARGET_COL].between(0, len(config.CLASS_NAMES) - 1).all()
    assert (df[config.TARGET_NAME_COL] == onehot.idxmax(axis=1)).all()
    assert not df.isna().any().any(), "Ada missing value"
    return df


def make_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Membuat stratified train-test split dan menyimpannya.

    HANYA dijalankan sekali oleh Anggota 1 (notebook 01). Hasil disimpan ke
    config.TRAIN_FILE dan config.TEST_FILE, lalu di-commit ke GitHub.
    Memakai config.TEST_SIZE dan config.RANDOM_STATE, stratify pada target.

    Returns
    -------
    (train_df, test_df) dengan kolom sama seperti load_raw().
    """
    df = load_raw()
    train_df, test_df = train_test_split(
        df,
        test_size=config.TEST_SIZE,
        stratify=df[config.TARGET_COL],
        random_state=config.RANDOM_STATE,
    )

    # Tidak bocor: index asli train dan test tidak beririsan dan lengkap
    assert set(train_df.index).isdisjoint(test_df.index), "Baris train dan test beririsan"
    assert len(train_df) + len(test_df) == len(df)
    assert len(train_df) == 1552 and len(test_df) == 389, (len(train_df), len(test_df))
    # Setiap kelas muncul di kedua bagian
    assert train_df[config.TARGET_COL].nunique() == len(config.CLASS_NAMES)
    assert test_df[config.TARGET_COL].nunique() == len(config.CLASS_NAMES)

    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Pengaman: kalau file sudah ada, jangan ditimpa dengan isi yang berbeda.
    # Split yang sama (seed sama) boleh dijalankan ulang tanpa mengubah apa pun.
    if config.TRAIN_FILE.exists() or config.TEST_FILE.exists():
        old_train = pd.read_csv(config.TRAIN_FILE)
        old_test = pd.read_csv(config.TEST_FILE)
        same = (old_train.equals(train_df.astype(old_train.dtypes.to_dict()))
                and old_test.equals(test_df.astype(old_test.dtypes.to_dict())))
        if not same:
            raise RuntimeError(
                "train.csv/test.csv sudah ada dan isinya BERBEDA dari split baru. "
                "Split tidak ditimpa. Hapus file lama secara manual hanya jika kelompok sudah sepakat."
            )
        return train_df, test_df

    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(config.TRAIN_FILE, index=False)
    test_df.to_csv(config.TEST_FILE, index=False)
    return train_df, test_df


def _read_processed(path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} belum ada. Pull repo terbaru, atau Anggota 1 menjalankan notebook 01 (make_split)."
        )
    return pd.read_csv(path)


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
    cols = features.get_features(scenario)     # ValueError untuk skenario tak dikenal
    train_df = _read_processed(config.TRAIN_FILE)
    test_df = _read_processed(config.TEST_FILE)

    X_train, X_test = train_df[cols], test_df[cols]
    y_train = train_df[config.TARGET_COL].astype(int)
    y_test = test_df[config.TARGET_COL].astype(int)

    # Pengecekan ringan (murah, jalan setiap kali dipanggil)
    assert len(X_train) == len(y_train) == 1552, len(X_train)
    assert len(X_test) == len(y_test) == 389, len(X_test)
    assert list(X_train.columns) == cols and len(cols) == len(config.SCENARIOS[scenario])
    assert config.TARGET_COL not in cols and config.TARGET_NAME_COL not in cols, "Target bocor ke fitur"
    return X_train, X_test, y_train, y_test


def load_groups() -> pd.Series:
    """Label grup produksi untuk baris data TRAIN (index sejajar dengan X_train).

    Dipakai sebagai argumen groups pada StratifiedGroupKFold. Tersedia untuk
    skenario apa pun, termasuk B yang tidak memuat kolom konteks.
    """
    train_df = _read_processed(config.TRAIN_FILE)
    groups = features.make_groups(train_df)
    assert len(groups) == 1552 and groups.index.equals(train_df.index)
    return groups
