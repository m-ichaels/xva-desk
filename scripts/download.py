"""Download the free public inputs and write the derived CSVs in data/.

Sources (no keys, no logins):
  * Bank of England UK OIS (SONIA) spot curves, daily: latest-yield-curve-data.zip (current month) and
    oisddata.zip (history). Continuously compounded zero rates, 1 month to 25 years.
  * US Treasury daily par yield curve rates (CMT), treasury.gov CSV, one file per year.
  * Bank of England series XUDLUSS: spot GBPUSD (US dollars per pound), London 4 pm.

Raw files go to data/raw/ (not committed); data/provenance.json records the URL, retrieval time (UTC),
size and SHA-256 of every raw file, and the date range of every derived file.

    python scripts/download.py
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

try:  # keep the machine responsive: one logical CPU
    import psutil

    psutil.Process().cpu_affinity([2])
except Exception:  # pragma: no cover - affinity is a convenience, not a requirement
    pass

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) research-download"}

BOE_LATEST = "https://www.bankofengland.co.uk/-/media/boe/files/statistics/yield-curves/latest-yield-curve-data.zip"
BOE_HIST = "https://www.bankofengland.co.uk/-/media/boe/files/statistics/yield-curves/oisddata.zip"
TREASURY = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/"
    "{y}/all?type=daily_treasury_yield_curve&field_tdr_date_value={y}&page&_format=csv"
)
BOE_FX = (
    "https://www.bankofengland.co.uk/boeapps/database/_iadb-fromshowcolumns.asp?csv.x=yes&Datefrom=01/Nov/2024"
    "&Dateto=now&SeriesCodes=XUDLUSS&CSVF=TN&UsingCodes=Y&VPD=Y&VFD=N"
)
FIRST_DATE = pd.Timestamp("2024-11-01")
TREASURY_YEARS = (2024, 2025, 2026)


def fetch(url: str, name: str, record: dict) -> bytes:
    r = requests.get(url, headers=UA, timeout=120)
    r.raise_for_status()
    body = r.content
    (RAW / name).write_bytes(body)
    record[name] = {
        "url": url,
        "retrieved_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bytes": len(body),
        "sha256": hashlib.sha256(body).hexdigest(),
    }
    return body


def _sheet_rows(wb, sheet: str):
    rows = list(wb[sheet].iter_rows(values_only=True))
    years_row = next(r for r in rows if r and r[0] == "years:")
    mats = [float(x) for x in years_row[1:] if x is not None]
    out = {}
    for r in rows:
        if not r or not isinstance(r[0], dt.datetime):
            continue
        vals = [np.nan if (x is None or isinstance(x, str)) else float(x) for x in r[1 : 1 + len(mats)]]
        if np.all(np.isnan(vals)):
            continue  # holidays carry an empty row
        out[pd.Timestamp(r[0])] = vals
    return np.array(mats), out


def boe_spot_curves(xlsx_bytes: bytes) -> pd.DataFrame:
    """Spot (zero) curves from one BoE OIS workbook: the monthly short end to 5y, then the 6-monthly curve beyond 5y."""
    import openpyxl

    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes), read_only=True, data_only=True)
    m_short, short = _sheet_rows(wb, "3. spot, short end")
    m_long, long_ = _sheet_rows(wb, "4. spot curve")
    keep_long = m_long > 5.0 + 1e-9
    cols = np.round(np.concatenate([m_short, m_long[keep_long]]), 6)
    rows = {}
    for d in sorted(set(short) | set(long_)):
        if d < FIRST_DATE:
            continue
        s = short.get(d, [np.nan] * len(m_short))
        l = np.array(long_.get(d, [np.nan] * len(m_long)))[keep_long]
        rows[d] = np.concatenate([s, l])
    return pd.DataFrame.from_dict(rows, orient="index", columns=[f"{c:g}" for c in cols])


def compounding_check(xlsx_bytes: bytes) -> dict:
    """On the workbook's last date, compare the spot curve with the integral of the Bank's own instantaneous forward
    curve (short-end sheets, trapezoid rule, f(0) extrapolated linearly) at 1 to 5 years: continuously compounded spot
    rates z(T) satisfy z(T) T = int_0^T f, annually compounded ones (1 + z)^T = exp(int_0^T f)."""
    import openpyxl

    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes), read_only=True, data_only=True)
    m_f, fwd = _sheet_rows(wb, "1. fwds, short end")
    m_s, spot = _sheet_rows(wb, "3. spot, short end")
    d = max(set(fwd) & set(spot))
    f = np.array(fwd[d]) / 100.0
    s = np.array(spot[d]) / 100.0
    ok = ~np.isnan(f)
    t = np.concatenate([[0.0], m_f[ok]])
    ff = np.concatenate([[2 * f[ok][0] - f[ok][1]], f[ok]])
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (ff[1:] + ff[:-1]) * np.diff(t))])
    out = {"date": str(d.date()), "tenors": [1, 2, 3, 4, 5], "continuous_bp": [], "annual_bp": []}
    for T in out["tenors"]:
        i = int(np.argmin(abs(t - T)))
        z = float(s[int(np.argmin(abs(m_s - T)))])
        out["continuous_bp"].append(round(1e4 * (z - cum[i] / T), 2))
        out["annual_bp"].append(round(1e4 * (z - np.expm1(cum[i] / T)), 2))
    return out


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    prov: dict = {"raw": {}, "derived": {}}

    # --- GBP: BoE OIS spot curves -------------------------------------------------------------------------
    frames = []
    hist = zipfile.ZipFile(io.BytesIO(fetch(BOE_HIST, "oisddata.zip", prov["raw"])))
    for n in hist.namelist():
        if n.endswith(".xlsx") and ("2016" in n or "2025" in n):  # 2016-2024 (for Nov-Dec 2024) and 2025-present
            frames.append(boe_spot_curves(hist.read(n)))
    latest = zipfile.ZipFile(io.BytesIO(fetch(BOE_LATEST, "latest-yield-curve-data.zip", prov["raw"])))
    frames.append(boe_spot_curves(latest.read("OIS daily data current month.xlsx")))
    prov["gbp_compounding_check"] = compounding_check(latest.read("OIS daily data current month.xlsx"))
    gbp = pd.concat(frames)
    gbp = gbp[~gbp.index.duplicated(keep="last")].sort_index()
    gbp = gbp.dropna(axis=1, how="all")
    gbp.index.name = "date"
    gbp.to_csv(OUT / "gbp_ois_spot.csv", float_format="%.6f")

    # --- USD: Treasury par yield curve --------------------------------------------------------------------
    parts = []
    for y in TREASURY_YEARS:
        body = fetch(TREASURY.format(y=y), f"treasury_par_{y}.csv", prov["raw"])
        parts.append(pd.read_csv(io.BytesIO(body)))
    usd = pd.concat(parts, ignore_index=True)
    usd["date"] = pd.to_datetime(usd["Date"], format="%m/%d/%Y")
    usd = usd.drop(columns=["Date"]).set_index("date").sort_index()
    usd = usd[~usd.index.duplicated(keep="last")]
    usd = usd[usd.index >= FIRST_DATE]
    usd.to_csv(OUT / "usd_treasury_par.csv", float_format="%.4f")

    # --- GBPUSD spot: BoE XUDLUSS -------------------------------------------------------------------------
    body = fetch(BOE_FX, "boe_XUDLUSS.csv", prov["raw"])
    fx = pd.read_csv(io.BytesIO(body))
    fx["date"] = pd.to_datetime(fx["DATE"], format="%d %b %Y")
    fx = fx.set_index("date")[["XUDLUSS"]].rename(columns={"XUDLUSS": "gbpusd"}).sort_index()
    fx.to_csv(OUT / "gbpusd.csv", float_format="%.4f")

    for name, df in (("gbp_ois_spot.csv", gbp), ("usd_treasury_par.csv", usd), ("gbpusd.csv", fx)):
        prov["derived"][name] = {
            "rows": int(len(df)),
            "first_date": str(df.index.min().date()),
            "last_date": str(df.index.max().date()),
            "columns": list(map(str, df.columns)),
        }
    prov["derived"]["gbp_ois_spot.csv"]["units"] = (
        "percent, continuously compounded zero rates; column = maturity in years"
    )
    prov["derived"]["usd_treasury_par.csv"]["units"] = "percent, par yields on a bond-equivalent (semi-annual) basis"
    prov["derived"]["gbpusd.csv"]["units"] = "US dollars per pound sterling, London 4 pm (BoE XUDLUSS)"
    (OUT / "provenance.json").write_text(json.dumps(prov, indent=2))
    print(json.dumps(prov["derived"], indent=1)[:2000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
