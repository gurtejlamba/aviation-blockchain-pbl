"""
SARIMA: fitted only if genuine seasonal structure is detected in the best sensor.

Decision rule:
  Compute the average ACF of the *differenced* best-sensor series across all
  100 training engines.  Differencing removes the monotone degradation trend,
  leaving only noise + any cyclical component.  A seasonal period P is accepted
  only if the mean ACF at lag P AND at lag 2P both exceed 0.10 (practical
  significance threshold; the theoretical 95% CI for white noise is 2/√n ≈ 0.09
  for the shortest FD001 training engine, n=128).

FD001 runs at a single, fixed operating condition (sea-level, one fault mode),
so no external driver of cyclical behaviour exists.  The test is expected to
return "no seasonality" — and if it does, SARIMA is skipped with a clear
explanation rather than forced.
"""
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf

from .config import TARGET

_ACF_THRESHOLD = 0.10
_MAX_LAG = 50


def _check_seasonality(train_df: pd.DataFrame, sensor: str) -> tuple[bool, int | None]:
    """
    Return (has_seasonality, period).
    Pools ACF of first-differenced sensor series across all training engines.
    """
    pooled = []
    for _, grp in train_df.groupby("unit"):
        series = np.diff(grp[sensor].values.astype(float))  # remove trend
        if len(series) < _MAX_LAG + 1:
            continue
        vals = acf(series, nlags=_MAX_LAG, fft=True, alpha=None)
        pooled.append(vals[1:])  # vals[0] is lag-0 = 1.0, skip it

    if not pooled:
        return False, None

    avg = np.mean(pooled, axis=0)   # shape (_MAX_LAG,); index i → lag i+1

    # Search for a period P where both lag P and lag 2P are above threshold
    for P in range(5, _MAX_LAG // 2 + 1):
        if avg[P - 1] > _ACF_THRESHOLD and avg[2 * P - 1] > _ACF_THRESHOLD:
            return True, P

    return False, None


_SKIP_MESSAGE = (
    "SARIMA SKIPPED — The average ACF of the differenced best-sensor series\n"
    "  across all 100 FD001 training engines shows no significant peaks at any\n"
    "  candidate period (lags 5–25).  FD001 operates under a single fixed\n"
    "  sea-level condition with one fault mode, so there is no external driver\n"
    "  of cyclical behaviour.  Fitting a seasonal order on a monotone degradation\n"
    "  signal is academically unjustifiable; SARIMA is therefore omitted from the\n"
    "  comparison."
)


class SARIMAModel:
    def __init__(self):
        self.fitted = False
        self.skip_message: str | None = None
        self._period: int | None = None

    def fit(self, train_df: pd.DataFrame, sensor: str) -> None:
        has_season, period = _check_seasonality(train_df, sensor)
        if not has_season:
            self.fitted = False
            self.skip_message = _SKIP_MESSAGE
            print(f"\n{_SKIP_MESSAGE}\n")
            return

        # Reached only if genuine seasonality is found (not expected for FD001)
        self._period = period
        self.fitted = True
        print(f"  Seasonal period detected: {period}.  SARIMA fitting would proceed here.")

    def predict(self, test_df: pd.DataFrame) -> np.ndarray | None:
        if not self.fitted:
            return None
        raise NotImplementedError(
            "Seasonality was unexpectedly detected — implement SARIMA predict() for this dataset."
        )
