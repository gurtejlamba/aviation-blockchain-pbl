"""
ARIMA baseline: univariate sensor → ARIMA smoothing → linear RUL mapping.

Protocol:
  1. Pick sensor with highest |correlation| to RUL_clipped in train data.
  2. Fit LinearRegression(sensor → RUL_clipped) on all training rows.
  3. For each test engine:
       a. Fit ARIMA on the engine's sensor time series.
       b. Take the in-sample fitted value at the last observed cycle
          (i.e. ARIMA-smoothed current sensor reading).
       c. Map through the linear regression to get a predicted RUL.

This avoids two mistakes common in student ARIMA-for-RUL work:
  - Forecasting sensor values into the unknown future (wrong task).
  - Fitting ARIMA on the RUL labels (data leakage from ground truth).
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.arima.model import ARIMA

from .config import FEATURE_COLS, TARGET

# Candidate ARIMA orders tried in sequence; best by AIC is kept.
# d=1 handles the monotone degradation trend; p,q ≤ 2 avoids over-fitting
# on short test trajectories.
_CANDIDATES = [
    (1, 1, 1),
    (2, 1, 2),
    (2, 1, 1),
    (1, 1, 0),
    (0, 1, 1),
    (1, 0, 0),  # AR(1) fallback for very short series
]


def _pick_best_sensor(train_df: pd.DataFrame) -> str:
    corrs = train_df[FEATURE_COLS].corrwith(train_df[TARGET]).abs()
    best = corrs.idxmax()
    print(f"  Best degradation sensor: {best}  (|r| = {corrs[best]:.4f})")
    return best


def _fit_sensor_mapping(train_df: pd.DataFrame, sensor: str) -> LinearRegression:
    # Fit on numpy arrays (not DataFrame columns) so predict() never triggers
    # sklearn's feature-name mismatch warning.
    reg = LinearRegression()
    reg.fit(train_df[sensor].values.reshape(-1, 1), train_df[TARGET].values)
    return reg


def _arima_fitted_last(series: np.ndarray) -> float:
    """
    Fit ARIMA over `_CANDIDATES`, pick by AIC.
    Returns the in-sample fitted value at the last cycle (ARIMA-smoothed).
    Falls back to the raw last observation if all fits fail.
    """
    best_val = float(series[-1])
    best_aic = np.inf

    for order in _CANDIDATES:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = ARIMA(series, order=order).fit()
            if res.aic < best_aic:
                best_aic = res.aic
                best_val = float(res.fittedvalues.iloc[-1])
        except Exception:
            continue

    return best_val


class ARIMAModel:
    def __init__(self):
        self.sensor: str | None = None
        self._mapping: LinearRegression | None = None

    def fit(self, train_df: pd.DataFrame) -> None:
        self.sensor = _pick_best_sensor(train_df)
        self._mapping = _fit_sensor_mapping(train_df, self.sensor)
        print(f"  Sensor→RUL linear mapping fitted on {len(train_df):,} training rows.")

    def predict(self, test_df: pd.DataFrame) -> np.ndarray:
        """Return one RUL prediction per test engine (sorted by unit ID)."""
        preds = []
        for unit, grp in test_df.groupby("unit"):
            series = grp[self.sensor].values.astype(float)
            smoothed = _arima_fitted_last(series)
            rul = float(self._mapping.predict([[smoothed]])[0])
            preds.append(np.clip(rul, 0.0, 125.0))
        return np.array(preds, dtype=np.float32)
