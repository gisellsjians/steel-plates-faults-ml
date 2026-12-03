"""
Pemilik: Anggota 1. Anggota lain hanya MEMANGGIL fungsi di sini, tidak mengedit.
"""
from __future__ import annotations

import pandas as pd

from src import config


def get_features(scenario: str) -> list[str]:
    """Daftar nama kolom fitur untuk skenario "A", "B", "C", atau "D".

    Harus mengembalikan config.SCENARIOS[scenario] dan memunculkan ValueError
    jika kode skenario tidak dikenal.
    """
    if scenario not in config.SCENARIOS:
        raise ValueError(
            f"Skenario {scenario!r} tidak dikenal. Pilihan: {list(config.SCENARIOS)}"
        )
    # Salinan, supaya pemanggil tidak sengaja mengubah daftar di config
    return list(config.SCENARIOS[scenario])


def make_groups(df: pd.DataFrame) -> pd.Series:
    """Label grup produksi dari kombinasi kolom config.GROUP_COLS.

    Contoh label: "A300_70_1360". Satu label = satu kombinasi jenis baja,
    tebal pelat, dan Length_of_Conveyer. Index sejajar dengan df.
    """
    missing = [c for c in config.GROUP_COLS if c not in df.columns]
    if missing:
        raise KeyError(f"Kolom pembentuk grup tidak ada di df: {missing}")

    steel = df["TypeOfSteel_A300"].map({1: "A300", 0: "A400"})
    if steel.isna().any():
        raise ValueError("TypeOfSteel_A300 harus bernilai 0 atau 1")

    thickness = df["Steel_Plate_Thickness"].round().astype(int).astype(str)
    conveyer = df["Length_of_Conveyer"].round().astype(int).astype(str)

    groups = steel + "_" + thickness + "_" + conveyer
    groups.name = "group"
    return groups
