"""
src/data.py — Loading the raw UCI data, the train/test split, and production groups.

Owner: Member 1. Other members only CALL the functions here and do not edit them.
Function names, parameters, and output formats are a contract; do not change them without discussion.
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config
from src import features

# Expected size of the UCI dataset (used as checks)
N_ROWS = 1941
N_RAW_COLUMNS = 34          # 27 features + 7 one-hot defect columns
N_FEATURES = 27


def _read_column_names() -> list[str]:
    """Read the 34 column names from Faults27x7_var (one name per line)."""
    text = config.RAW_NAMES_FILE.read_text(encoding="utf-8")
    names = [line.strip() for line in text.splitlines()]   # strip() also removes "\r"
    names = [n for n in names if n]                          # drop empty lines
    # Some copies of the dataset (e.g. Kaggle) write "K_Scratch"; align with UCI
    names = ["K_Scatch" if n == "K_Scratch" else n for n in names]
    if len(names) != N_RAW_COLUMNS:
        raise ValueError(f"Faults27x7_var holds {len(names)} names, expected {N_RAW_COLUMNS}")
    if len(set(names)) != len(names):
        raise ValueError("Duplicate column names in Faults27x7_var")
    return names


def load_raw() -> pd.DataFrame:
    """Read the original UCI data.

    Returns
    -------
    DataFrame of 1941 rows with the 27 original features (names from Faults27x7_var),
    config.TARGET_COL (int 0-6), and config.TARGET_NAME_COL (class name).
    The seven one-hot defect columns are NOT returned.
    """
    names = _read_column_names()
    raw = pd.read_csv(config.RAW_DATA_FILE, sep=r"\s+", header=None, names=names)

    if raw.shape != (N_ROWS, N_RAW_COLUMNS):
        raise ValueError(f"Faults.NNA has shape {raw.shape}, expected ({N_ROWS}, {N_RAW_COLUMNS})")
    missing_cls = [c for c in config.CLASS_NAMES if c not in raw.columns]
    if missing_cls:
        raise ValueError(f"Class columns not found: {missing_cls}")

    onehot = raw[config.CLASS_NAMES]
    if not onehot.isin([0, 1]).all().all():
        raise ValueError("One-hot defect columns contain values other than 0/1")
    n_labels = onehot.sum(axis=1)
    if not (n_labels == 1).all():
        bad = n_labels[n_labels != 1]
        raise ValueError(f"{len(bad)} rows do not have exactly one label, e.g. index: {list(bad.index[:5])}")

    feature_cols = [c for c in names if c not in config.CLASS_NAMES]
    assert len(feature_cols) == N_FEATURES, f"{len(feature_cols)} features, expected {N_FEATURES}"

    df = raw[feature_cols].copy()
    # Class order = config.CLASS_NAMES (original UCI column order), so argmax -> 0..6
    df[config.TARGET_COL] = onehot.to_numpy().argmax(axis=1).astype(int)
    df[config.TARGET_NAME_COL] = df[config.TARGET_COL].map(dict(enumerate(config.CLASS_NAMES)))

    # Final checks
    assert df[config.TARGET_COL].between(0, len(config.CLASS_NAMES) - 1).all()
    assert (df[config.TARGET_NAME_COL] == onehot.idxmax(axis=1)).all()
    assert not df.isna().any().any(), "Missing values found"
    return df


def make_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create the stratified train-test split and save it.

    Run ONCE only, by Member 1 (notebook 01). The result is saved to
    config.TRAIN_FILE and config.TEST_FILE and then committed to GitHub.
    Uses config.TEST_SIZE and config.RANDOM_STATE, stratified on the target.

    Returns
    -------
    (train_df, test_df) with the same columns as load_raw().
    """
    df = load_raw()
    train_df, test_df = train_test_split(
        df,
        test_size=config.TEST_SIZE,
        stratify=df[config.TARGET_COL],
        random_state=config.RANDOM_STATE,
    )

    # No leakage: the original train and test indices do not overlap and cover all rows
    assert set(train_df.index).isdisjoint(test_df.index), "Train and test rows overlap"
    assert len(train_df) + len(test_df) == len(df)
    assert len(train_df) == 1552 and len(test_df) == 389, (len(train_df), len(test_df))
    # Every class appears in both parts
    assert train_df[config.TARGET_COL].nunique() == len(config.CLASS_NAMES)
    assert test_df[config.TARGET_COL].nunique() == len(config.CLASS_NAMES)

    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Safeguard: if the files already exist, never overwrite them with different content.
    # The same split (same seed) can be re-run without changing anything.
    if config.TRAIN_FILE.exists() or config.TEST_FILE.exists():
        old_train = pd.read_csv(config.TRAIN_FILE)
        old_test = pd.read_csv(config.TEST_FILE)
        same = (old_train.equals(train_df.astype(old_train.dtypes.to_dict()))
                and old_test.equals(test_df.astype(old_test.dtypes.to_dict())))
        if not same:
            raise RuntimeError(
                "train.csv/test.csv already exist and DIFFER from the new split. "
                "The split was not overwritten. Delete the old files by hand only if the group agrees."
            )
        return train_df, test_df

    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(config.TRAIN_FILE, index=False)
    test_df.to_csv(config.TEST_FILE, index=False)
    return train_df, test_df


def _read_processed(path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist yet. Pull the latest repo, or Member 1 runs notebook 01 (make_split)."
        )
    return pd.read_csv(path)


def load_split(scenario: str = "A"):
    """Read the saved train/test sets with the features of the given scenario.

    Parameters
    ----------
    scenario : "A", "B", "C", or "D" (see config.SCENARIOS)

    Returns
    -------
    X_train, X_test : DataFrame, columns = features.get_features(scenario)
    y_train, y_test : Series of int 0-6
    """
    cols = features.get_features(scenario)     # ValueError for an unknown scenario
    train_df = _read_processed(config.TRAIN_FILE)
    test_df = _read_processed(config.TEST_FILE)

    X_train, X_test = train_df[cols], test_df[cols]
    y_train = train_df[config.TARGET_COL].astype(int)
    y_test = test_df[config.TARGET_COL].astype(int)

    # Light checks (cheap, run on every call)
    assert len(X_train) == len(y_train) == 1552, len(X_train)
    assert len(X_test) == len(y_test) == 389, len(X_test)
    assert list(X_train.columns) == cols and len(cols) == len(config.SCENARIOS[scenario])
    assert config.TARGET_COL not in cols and config.TARGET_NAME_COL not in cols, "Target leaked into the features"
    return X_train, X_test, y_train, y_test


def load_groups() -> pd.Series:
    """Production-group labels for the TRAIN rows (index aligned with X_train).

    Used as the groups argument of StratifiedGroupKFold. Available for
    any scenario, including B, which does not contain the context columns.
    """
    train_df = _read_processed(config.TRAIN_FILE)
    groups = features.make_groups(train_df)
    assert len(groups) == 1552 and groups.index.equals(train_df.index)
    return groups
