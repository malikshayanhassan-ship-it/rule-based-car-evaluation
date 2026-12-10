"""
data.py - Loading and encoding the UCI Car Evaluation dataset.

Dataset: Bohanec, M. (1988) Car Evaluation [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C5JP48
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Attribute names in the order they appear in car.data
ATTRIBUTES = ["buying", "maint", "doors", "persons", "lug_boot", "safety"]

# Value domains, listed from "worst" to "best" for the buyer where an order
# exists. Keeping a fixed order makes the integer encoding reproducible.
DOMAINS = {
    "buying": ["vhigh", "high", "med", "low"],
    "maint": ["vhigh", "high", "med", "low"],
    "doors": ["2", "3", "4", "5more"],
    "persons": ["2", "4", "more"],
    "lug_boot": ["small", "med", "big"],
    "safety": ["low", "med", "high"],
}

# The class label is ordinal: unacc < acc < good < vgood.
CLASSES = ["unacc", "acc", "good", "vgood"]
CLASS_INDEX = {c: i for i, c in enumerate(CLASSES)}

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "car.data"


def load_car_data(path: str | Path = DEFAULT_PATH) -> pd.DataFrame:
    """Read car.data into a DataFrame with named columns (all strings)."""
    df = pd.read_csv(path, header=None, names=ATTRIBUTES + ["class"], dtype=str)
    # Basic integrity checks: no missing values and only known symbols.
    assert not df.isna().any().any(), "Unexpected missing values"
    for attr, values in DOMAINS.items():
        unknown = set(df[attr]) - set(values)
        assert not unknown, f"Unknown values in {attr}: {unknown}"
    assert set(df["class"]) <= set(CLASSES), "Unknown class label"
    return df


def encode(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Integer-encode attributes (X) and the class (y) using DOMAINS/CLASSES."""
    X = np.column_stack(
        [df[a].map({v: i for i, v in enumerate(DOMAINS[a])}).to_numpy() for a in ATTRIBUTES]
    ).astype(np.int64)
    y = df["class"].map(CLASS_INDEX).to_numpy().astype(np.int64)
    return X, y


def decode_row(codes) -> dict:
    """Turn one integer-encoded row back into a facts dictionary."""
    return {a: DOMAINS[a][int(c)] for a, c in zip(ATTRIBUTES, codes)}


def attribute_space() -> pd.DataFrame:
    """Every possible combination of attribute values (4*4*4*3*3*3 = 1728).

    Used to verify the expert system's knowledge base for completeness and
    consistency WITHOUT looking at any class labels.
    """
    grids = np.meshgrid(*[np.arange(len(DOMAINS[a])) for a in ATTRIBUTES], indexing="ij")
    codes = np.column_stack([g.ravel() for g in grids])
    return pd.DataFrame(
        {a: [DOMAINS[a][c] for c in codes[:, j]] for j, a in enumerate(ATTRIBUTES)}
    )
