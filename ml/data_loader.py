"""Load FD001 CSVs and construct GRU input windows.

Normalisation strategy:
  One StandardScaler is fitted on ALL training rows (global scaler).  The same
  scaler is applied to training windows and test windows alike.  This is the
  correct "fit on train only" approach for C-MAPSS RUL prediction: preserving
  absolute sensor levels across engines is crucial because the level of
  sensor_11 (and others) at a given cycle is the primary signal for where in
  the degradation curve the engine sits.

  Per-engine z-scoring (fitting a new scaler per engine) destroys this signal
  because it removes the between-engine mean differences that distinguish a
  healthy engine from a degraded one.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .config import FEATURE_COLS, TARGET, TRAIN_CSV, TEST_CSV, WINDOW_SIZE


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(TRAIN_CSV)
    test = pd.read_csv(TEST_CSV)
    return train, test


def last_rows(df: pd.DataFrame) -> pd.DataFrame:
    """One row per engine — the FD001 evaluation cut point."""
    return df.groupby("unit").last().reset_index()


def fit_scaler(train_df: pd.DataFrame) -> StandardScaler:
    """Fit one StandardScaler on all training rows. Never touch test data here."""
    sc = StandardScaler()
    sc.fit(train_df[FEATURE_COLS].values.astype(np.float32))
    return sc


def build_windows(
    df: pd.DataFrame,
    scaler: StandardScaler,
    window: int = WINDOW_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Slide a window of `window` cycles over each engine's feature series.
    All features are normalised with the pre-fitted global `scaler`.

    Returns:
        X — (N, window, F) float32
        y — (N,) float32  — RUL_clipped at the last step of each window
    """
    X_list, y_list = [], []

    for _, grp in df.groupby("unit"):
        features = scaler.transform(grp[FEATURE_COLS].values.astype(np.float32))
        targets = grp[TARGET].values.astype(np.float32)

        # Left-pad engines shorter than the window with their first row
        if len(features) < window:
            pad = window - len(features)
            features = np.vstack([np.tile(features[0], (pad, 1)), features])
            targets = np.concatenate([np.full(pad, targets[0], dtype=np.float32), targets])

        for i in range(window, len(features) + 1):
            X_list.append(features[i - window : i])
            y_list.append(targets[i - 1])

    return (
        np.array(X_list, dtype=np.float32),
        np.array(y_list, dtype=np.float32),
    )


def build_test_windows(
    test_df: pd.DataFrame,
    scaler: StandardScaler,
    window: int = WINDOW_SIZE,
) -> tuple[np.ndarray, np.ndarray, list]:
    """
    For each test engine: apply the global scaler, then extract the LAST
    `window` cycles as a single prediction sample.

    Returns:
        X     — (n_engines, window, F) float32
        y     — (n_engines,) float32  — ground-truth RUL_clipped at cut point
        units — list of engine IDs in sorted order
    """
    X_list, y_list, units = [], [], []

    for unit, grp in test_df.groupby("unit"):
        features = scaler.transform(grp[FEATURE_COLS].values.astype(np.float32))
        targets = grp[TARGET].values.astype(np.float32)

        if len(features) < window:
            pad = window - len(features)
            features = np.vstack([np.tile(features[0], (pad, 1)), features])

        X_list.append(features[-window:])
        y_list.append(targets[-1])
        units.append(unit)

    return (
        np.array(X_list, dtype=np.float32),
        np.array(y_list, dtype=np.float32),
        units,
    )
