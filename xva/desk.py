"""The desk's market, model, netting set and credit inputs on the valuation date."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import calibrate, data
from .credit import flat_cds_curve
from .curves import ZeroCurve
from .engine import MPOR_10BD, Credit, exposure_dates
from .hw import HullWhite
from .model import CrossCurrencyModel
from .products import CrossCurrencySwap, FXForward, Swap

# Credit and margin inputs. Free CDS quotes are scarce, so spreads are inputs, with a sensitivity table.
CPTY_CDS_BP = 100.0  # the counterparty, a BBB-type UK corporate
OWN_CDS_BP = 50.0  # the bank
RECOVERY = 0.40
FUNDING_SPREAD_BP = 50.0  # unsecured funding over OIS
CSA_THRESHOLD = 10e6  # USD, two-way
CDS_TENORS = (1, 3, 5, 7, 10)


@dataclass
class Market:
    date: pd.Timestamp
    usd: ZeroCurve
    gbp: ZeroCurve
    fx0: float
    hw_usd: calibrate.HWFit
    hw_gbp: calibrate.HWFit
    fx_vol: float
    fx_vol_obs: int
    vol_1y_2y_bp: dict  # realised zero-rate vol at 1 and 2 years, to show why the 1-year point is left out
    fit_with_1y: dict  # the Hull-White fit if the 1-year point were included
    corr: np.ndarray
    corr_obs: int

    def model(self) -> CrossCurrencyModel:
        return CrossCurrencyModel(
            HullWhite(self.hw_usd.a, self.hw_usd.sigma, self.usd),
            HullWhite(self.hw_gbp.a, self.hw_gbp.sigma, self.gbp),
            self.fx0,
            self.fx_vol,
            self.corr,
        )


def load_market(date=None) -> Market:
    gbp = data.load_gbp()
    usd = data.load_usd_par()
    fx = data.load_fx()
    vd = pd.Timestamp(date) if date is not None else data.valuation_date(gbp, usd, fx)
    tenors = [1.0, *calibrate.CAL_TENORS]
    hist = {"GBP": calibrate.gbp_zero_history(gbp, tenors), "USD": calibrate.usd_zero_history(usd, tenors)}
    cal = [float(t) for t in calibrate.CAL_TENORS]
    gz, uz = hist["GBP"][cal], hist["USD"][cal]
    fit_g = calibrate.fit_hull_white(gz, vd)
    fit_u = calibrate.fit_hull_white(uz, vd)
    vol, n_vol = calibrate.fx_vol(fx, vd)
    corr, n_corr = calibrate.correlations(gz, uz, fx, fit_g.a, fit_u.a, vd)
    with_1y = {c: calibrate.fit_hull_white(z, vd) for c, z in hist.items()}
    return Market(
        date=vd,
        usd=data.usd_curve(usd, vd),
        gbp=data.gbp_curve(gbp, vd),
        fx0=float(fx.loc[vd]),
        hw_usd=fit_u,
        hw_gbp=fit_g,
        fx_vol=vol,
        fx_vol_obs=n_vol,
        fit_with_1y={
            c: {"a": f.a, "sigma_bp": f.sigma * 1e4, "a_at_lower_bound": bool(f.a < calibrate.A_BOUNDS[0] * 1.01)}
            for c, f in with_1y.items()
        },
        vol_1y_2y_bp={c: calibrate.realised_vol_bp(z[[1.0, 2.0]], vd).round(1).tolist() for c, z in hist.items()},
        corr=corr,
        corr_obs=n_corr,
    )


def netting_set(mkt: Market) -> list:
    """A UK corporate's hedges with the bank, all struck at market today (the bank's side is described).

    1. GBP 10y SONIA swap, GBP 100m: the client pays fixed on its floating-rate debt, so the bank receives fixed.
    2. USD 5y SOFR swap, USD 150m: the client receives fixed on a fixed-rate bond it issued, so the bank pays fixed.
    3. 1y GBPUSD forward, GBP 50m: the client sells its dollar revenue for pounds, so the bank sells GBP 50m.
    4. 5y fixed-fixed cross-currency swap, GBP 75m: the client swaps a USD bond into GBP, so the bank pays USD fixed
       and the USD notional and receives GBP fixed and the GBP notional at maturity.
    """
    fwd1 = mkt.fx0 * mkt.gbp.df(1.0) / mkt.usd.df(1.0)
    return [
        Swap("GBP", 100e6, mkt.gbp.par_swap_rate(10), 10, receive_fixed=True, name="GBP 10y swap, receive fixed"),
        Swap("USD", 150e6, mkt.usd.par_swap_rate(5), 5, receive_fixed=False, name="USD 5y swap, pay fixed"),
        FXForward(-50e6, float(fwd1), 1.0, name="1y GBPUSD forward, sell GBP"),
        CrossCurrencySwap(
            75e6,
            75e6 * mkt.fx0,
            mkt.gbp.par_swap_rate(5),
            mkt.usd.par_swap_rate(5),
            5,
            receive_usd=False,
            name="5y GBP/USD cross-currency swap, receive GBP",
        ),
    ]


def candidates(mkt: Market) -> list:
    """New trades priced for incremental XVA, each in both directions."""
    k7 = mkt.usd.par_swap_rate(7)
    fwd2 = float(mkt.fx0 * mkt.gbp.df(2.0) / mkt.usd.df(2.0))
    return [
        Swap("USD", 100e6, k7, 7, receive_fixed=True, name="USD 7y swap, receive fixed"),
        Swap("USD", 100e6, k7, 7, receive_fixed=False, name="USD 7y swap, pay fixed"),
        FXForward(50e6, fwd2, 2.0, name="2y GBPUSD forward, buy GBP"),
        FXForward(-50e6, fwd2, 2.0, name="2y GBPUSD forward, sell GBP"),
    ]


def credit(mkt: Market, cpty_bp: float = CPTY_CDS_BP, own_bp: float = OWN_CDS_BP,
           funding_bp: float = FUNDING_SPREAD_BP) -> Credit:
    return Credit(
        cpty=flat_cds_curve(cpty_bp, mkt.usd, RECOVERY, CDS_TENORS),
        own=flat_cds_curve(own_bp, mkt.usd, RECOVERY, CDS_TENORS),
        recovery_cpty=RECOVERY,
        recovery_own=RECOVERY,
        funding_spread=funding_bp * 1e-4,
    )


def grid(mkt: Market) -> np.ndarray:
    """One exposure grid for every run: month-ends to 10 years plus the margin windows after payment dates."""
    trades = netting_set(mkt) + candidates(mkt)
    pays = np.unique(np.concatenate([t.event_times for t in trades]))
    return exposure_dates(float(pays.max()), 12, pays, MPOR_10BD)
