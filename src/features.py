"""
src/features.py — Feature scenarios and production-group labels.

Owner: Member 1. Other members only CALL the functions here and do not edit them.
Function names, parameters, and output formats are a contract; do not change them without discussion.
"""
from __future__ import annotations

import pandas as pd

from src import config


def get_features(scenario: str) -> list[str]:
    """Feature column names for scenario "A", "B", "C", or "D".

    Must return config.SCENARIOS[scenario] and raise ValueError
    if the scenario code is unknown.
    """
    if scenario not in config.SCENARIOS:
        raise ValueError(
            f"Unknown scenario {scenario!r}. Options: {list(config.SCENARIOS)}"
        )
    # Return a copy, so that callers cannot change the list in config by accident
    return list(config.SCENARIOS[scenario])


def make_groups(df: pd.DataFrame) -> pd.Series:
    """Production-group label built from the columns in config.GROUP_COLS.

    Example label: "A300_70_1360". One label = one combination of steel type,
    plate thickness, and Length_of_Conveyer. The index is aligned with df.
    """
    missing = [c for c in config.GROUP_COLS if c not in df.columns]
    if missing:
        raise KeyError(f"Group columns missing from df: {missing}")

    steel = df["TypeOfSteel_A300"].map({1: "A300", 0: "A400"})
    if steel.isna().any():
        raise ValueError("TypeOfSteel_A300 must be 0 or 1")

    thickness = df["Steel_Plate_Thickness"].round().astype(int).astype(str)
    conveyer = df["Length_of_Conveyer"].round().astype(int).astype(str)

    groups = steel + "_" + thickness + "_" + conveyer
    groups.name = "group"
    return groups
