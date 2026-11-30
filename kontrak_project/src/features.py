"""
Pemilik: Anggota 1. Anggota lain hanya MEMANGGIL fungsi di sini, tidak mengedit.
"""
import pandas as pd

from src import config


def get_features(scenario: str) -> list[str]:
    """Daftar nama kolom fitur untuk skenario "A", "B", "C", atau "D".

    Harus mengembalikan config.SCENARIOS[scenario] dan memunculkan ValueError
    jika kode skenario tidak dikenal.
    """
    raise NotImplementedError


def make_groups(df: pd.DataFrame) -> pd.Series:
    """Label grup produksi dari kombinasi kolom config.GROUP_COLS.

    Contoh label: "A300_70_1360". Satu label = satu kombinasi jenis baja,
    tebal pelat, dan Length_of_Conveyer. Index sejajar dengan df.
    """
    raise NotImplementedError
