"""Loading the clinical transcriptions and attaching (synthetic) gold labels."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

TEXT_COL = "transcription"
ID_COL = "note_id"
LABEL_COL = "gold_label"


def load_transcriptions(path: Union[str, Path], text_col: str = TEXT_COL) -> pd.DataFrame:
    """Read the dataset and return one row per usable note.

    * Adds a stable ``note_id``: the CSV's unnamed index column if present,
      otherwise the row number.
    * Rows with an empty or missing transcription are dropped and their number
      is logged. There is nothing for the model to read, so they cannot be
      classified, but the drop is visible rather than silent.
    """
    df = pd.read_csv(path)
    if text_col not in df.columns:
        raise KeyError(f"column {text_col!r} not found in {path}; columns: {list(df.columns)}")

    if "Unnamed: 0" in df.columns:
        df = df.rename(columns={"Unnamed: 0": ID_COL})
    else:
        df.insert(0, ID_COL, np.arange(len(df)))
    if df[ID_COL].duplicated().any():
        raise ValueError(f"{ID_COL} is not unique in {path}")

    text = df[text_col].astype("string").str.strip()
    empty = text.isna() | (text == "")
    if empty.any():
        logger.warning("Dropping %d of %d rows with an empty %r", int(empty.sum()), len(df), text_col)
    df = df.loc[~empty].copy()
    df[text_col] = text[~empty].astype(str)
    logger.info("Loaded %d notes from %s", len(df), path)
    return df.reset_index(drop=True)


def add_random_labels(
    df: pd.DataFrame,
    seed: int = 42,
    pd_prevalence: float = 0.5,
    missing_fraction: float = 0.0,
    label_col: str = LABEL_COL,
) -> pd.DataFrame:
    """Attach random binary gold labels (1 = PD, 0 = Non-PD) for testing the evaluation code.

    ``missing_fraction`` blanks a random share of labels (``pd.NA``) to simulate
    notes that came through the SQL extract without a ground truth (Part 3.3).
    The column is pandas' nullable ``Int64``, so a missing label stays missing
    and is never coerced to 0.
    """
    if not 0.0 <= pd_prevalence <= 1.0 or not 0.0 <= missing_fraction < 1.0:
        raise ValueError("pd_prevalence must be in [0, 1] and missing_fraction in [0, 1)")
    rng = np.random.default_rng(seed)
    labels = pd.Series(rng.binomial(1, pd_prevalence, size=len(df)), index=df.index, dtype="Int64")
    labels[rng.random(len(df)) < missing_fraction] = pd.NA
    out = df.copy()
    out[label_col] = labels
    return out
