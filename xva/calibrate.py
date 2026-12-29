"""Model parameters from free histories, standing in for the implied data (swaption and FX option vols) a desk uses.

* Hull-White (a, sigma) per currency: the realised normal vol of daily zero-rate changes over the past year at
  2, 3, 5, 7 and 10 years is matched to the model's sigma * B(tau)/tau by weighted least squares
  (relative errors); sigma has a closed form given a, and a is a one-dimensional search.
* GBPUSD vol: realised vol of daily log returns over the past year (a stand-in for implied vol).
* Correlations of the GBP rate factor, the USD rate factor and GBPUSD: weekly changes over the past two years
  (weekly, because the BoE and Treasury curves close about four hours apart). Each week's rate-factor move is the
  least-squares projection of the zero-rate changes on the model loadings B(tau)/tau.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from .curves import treasury_zero_curve

CAL_TENORS = np.array([2.0, 3.0, 5.0, 7.0, 10.0])
DAYS_PER_YEAR = 252
A_BOUNDS = (1e-3, 1.0)


def loadings(a: float, tenors=CAL_TENORS) -> np.ndarray:
    tenors = np.asarray(tenors, float)
    return -np.expm1(-a * tenors) / (a * tenors)


def gbp_zero_history(gbp: pd.DataFrame, tenors=CAL_TENORS) -> pd.DataFrame:
    return gbp[[float(t) for t in tenors]].copy()


def usd_zero_history(usd_par: pd.DataFrame, tenors=CAL_TENORS) -> pd.DataFrame:
    rows = {}
    for d, r in usd_par.iterrows():
        r = r.dropna()
        if len(r) < 8:
            continue
        c = treasury_zero_curve(np.array(r.index, float), r.values)
        rows[d] = c.zero(np.asarray(tenors, float))
    return pd.DataFrame.from_dict(rows, orient="index", columns=[float(t) for t in tenors]).sort_index()


@dataclass
class HWFit:
    a: float
    sigma: float
    tenors: np.ndarray
    realised_bp: np.ndarray  # realised normal vol of zero-rate changes, bp a year
    model_bp: np.ndarray
    n_obs: int
    at_bound: bool


def fit_hull_white(zeros: pd.DataFrame, end, n_obs: int = DAYS_PER_YEAR) -> HWFit:
    z = zeros.loc[: pd.Timestamp(end)].iloc[-(n_obs + 1) :]
    dz = z.diff().dropna()
    s = dz.std(ddof=1).values * np.sqrt(DAYS_PER_YEAR)
    tenors = np.array(z.columns, float)

    def sigma_given(a):
        g = loadings(a, tenors) / s
        return np.sum(g) / np.sum(g * g)

    def loss(a):
        sig = sigma_given(a)
        return np.sum((1.0 - sig * loadings(a, tenors) / s) ** 2)

    r = minimize_scalar(loss, bounds=A_BOUNDS, method="bounded", options={"xatol": 1e-8})
    a = float(r.x)
    at_bound = a < A_BOUNDS[0] * 1.01 or a > A_BOUNDS[1] * 0.99
    sig = float(sigma_given(a))
    return HWFit(a, sig, tenors, s * 1e4, sig * loadings(a, tenors) * 1e4, len(dz), at_bound)


def realised_vol_bp(zeros: pd.DataFrame, end, n_obs: int = DAYS_PER_YEAR) -> pd.Series:
    """Realised normal vol (bp a year) of daily zero-rate changes at each tenor over the past year."""
    z = zeros.loc[: pd.Timestamp(end)].iloc[-(n_obs + 1):]
    return z.diff().dropna().std(ddof=1) * np.sqrt(DAYS_PER_YEAR) * 1e4


def fx_vol(fx: pd.Series, end, n_obs: int = DAYS_PER_YEAR) -> tuple[float, int]:
    x = np.log(fx.loc[: pd.Timestamp(end)].dropna().iloc[-(n_obs + 1) :])
    r = x.diff().dropna()
    return float(r.std(ddof=1) * np.sqrt(DAYS_PER_YEAR)), len(r)


def factor_moves(zeros: pd.DataFrame, a: float) -> pd.Series:
    g = loadings(a, np.array(zeros.columns, float))
    return (zeros.values @ g) / (g @ g)


def correlations(gbp_zeros, usd_zeros, fx, a_gbp, a_usd, end, years: int = 2):
    """3x3 correlation of weekly (Wednesday-to-Wednesday) moves in (USD factor, GBP factor, log GBPUSD)."""
    end = pd.Timestamp(end)
    start = end - pd.DateOffset(years=years)
    df = pd.DataFrame(
        {
            "usd": pd.Series(factor_moves(usd_zeros, a_usd), index=usd_zeros.index),
            "gbp": pd.Series(factor_moves(gbp_zeros, a_gbp), index=gbp_zeros.index),
            "fx": np.log(fx),
        }
    ).dropna()
    df = df.loc[start:end]
    wk = df.resample("W-WED").last().dropna().diff().dropna()
    c = np.corrcoef(wk[["usd", "gbp", "fx"]].values.T)
    return c, len(wk)
