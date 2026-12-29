"""Load the derived market data in data/ and build curves for a date."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .curves import ZeroCurve, treasury_zero_curve

DATA = Path(__file__).resolve().parents[1] / "data"

TREASURY_TENORS = {
    "1 Mo": 1 / 12,
    "1.5 Month": 1.5 / 12,
    "2 Mo": 2 / 12,
    "3 Mo": 3 / 12,
    "4 Mo": 4 / 12,
    "6 Mo": 6 / 12,
    "1 Yr": 1.0,
    "2 Yr": 2.0,
    "3 Yr": 3.0,
    "5 Yr": 5.0,
    "7 Yr": 7.0,
    "10 Yr": 10.0,
    "20 Yr": 20.0,
    "30 Yr": 30.0,
}


def load_gbp(data_dir: Path = DATA) -> pd.DataFrame:
    """BoE OIS spot curves: rows dates, columns maturity in years (float), values decimal zero rates."""
    df = pd.read_csv(data_dir / "gbp_ois_spot.csv", index_col=0, parse_dates=True)
    df.columns = [float(c) for c in df.columns]
    return df / 100.0


def load_usd_par(data_dir: Path = DATA) -> pd.DataFrame:
    df = pd.read_csv(data_dir / "usd_treasury_par.csv", index_col=0, parse_dates=True)
    df = df[[c for c in TREASURY_TENORS if c in df.columns]]
    df.columns = [TREASURY_TENORS[c] for c in df.columns]
    return df.sort_index(axis=1) / 100.0


def load_fx(data_dir: Path = DATA) -> pd.Series:
    return pd.read_csv(data_dir / "gbpusd.csv", index_col=0, parse_dates=True)["gbpusd"]


def gbp_curve(gbp: pd.DataFrame, date) -> ZeroCurve:
    row = gbp.loc[pd.Timestamp(date)].dropna()
    return ZeroCurve(np.array(row.index, float), row.values, "GBP SONIA OIS (BoE)")


def usd_curve(usd_par: pd.DataFrame, date) -> ZeroCurve:
    row = usd_par.loc[pd.Timestamp(date)].dropna()
    return treasury_zero_curve(np.array(row.index, float), row.values, "USD Treasury (par bootstrap)")


def valuation_date(gbp: pd.DataFrame, usd_par: pd.DataFrame, fx: pd.Series) -> pd.Timestamp:
    """The latest date on which all three sources publish."""
    common = gbp.index.intersection(usd_par.index).intersection(fx.dropna().index)
    return common.max()
