"""Trades in the netting set, valued in USD on simulated paths.

Conventions (stated, not market-exact): annual fixed and floating periods with year fraction 1, no business-day or
holiday adjustment; floating legs pay the overnight rate (SONIA or SOFR) compounded over each period and paid at
its end, discounted on the same curve (single-curve OIS); cash flows dated t are settled before the exposure at t.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .model import TIME_TOL, CrossCurrencyModel, Paths


def _sign(receive: bool) -> float:
    return 1.0 if receive else -1.0


@dataclass
class Swap:
    """Fixed-for-overnight (OIS) swap. `receive_fixed=True`: the bank receives the fixed rate."""

    ccy: str  # "USD" or "GBP"
    notional: float  # in the trade currency
    fixed_rate: float
    maturity: float  # years, whole number of years
    receive_fixed: bool
    name: str = ""
    freq: int = 1

    @property
    def pay_times(self) -> np.ndarray:
        n = int(round(self.maturity * self.freq))
        return np.arange(1, n + 1) / self.freq

    @property
    def event_times(self) -> np.ndarray:
        return self.pay_times

    def value(self, m: CrossCurrencyModel, p: Paths, k: int) -> np.ndarray:
        t = p.times[k]
        pays = self.pay_times
        live = pays > t + TIME_TOL
        if not live.any():
            return np.zeros(p.n)
        rem = pays[live]
        tau = 1.0 / self.freq
        start = rem[0] - tau  # start of the current period (a reset date, on the grid)
        P = m.zcbs(self.ccy, p, k, rem)
        fixed = self.fixed_rate * tau * P.sum(axis=0)
        if start > t + TIME_TOL:  # forward-starting (not used by the default netting set)
            floating = m.zcb(self.ccy, p, k, start) - P[-1]
        else:
            floating = m.compounding(self.ccy, p, p.k(start), k) - P[-1]
        v = _sign(self.receive_fixed) * self.notional * (fixed - floating)
        return v * m.fx(p, k) if self.ccy == "GBP" else v


@dataclass
class FXForward:
    """The bank buys `notional_gbp` pounds (sells if negative) for `strike` dollars per pound at `maturity`."""

    notional_gbp: float
    strike: float
    maturity: float
    name: str = ""

    @property
    def event_times(self) -> np.ndarray:
        return np.array([self.maturity])

    def value(self, m: CrossCurrencyModel, p: Paths, k: int) -> np.ndarray:
        t = p.times[k]
        if t >= self.maturity - TIME_TOL:
            return np.zeros(p.n)
        T = self.maturity
        return self.notional_gbp * (m.fx(p, k) * m.zcb("GBP", p, k, T) - self.strike * m.zcb("USD", p, k, T))


@dataclass
class CrossCurrencySwap:
    """Fixed-fixed GBP/USD swap with a final exchange of notionals (the initial exchange settled at inception).

    `receive_usd=True`: the bank receives USD fixed and the USD notional, and pays GBP fixed and the GBP notional.
    """

    notional_gbp: float
    notional_usd: float
    rate_gbp: float
    rate_usd: float
    maturity: float
    receive_usd: bool
    name: str = ""

    @property
    def pay_times(self) -> np.ndarray:
        return np.arange(1, int(round(self.maturity)) + 1, dtype=float)

    @property
    def event_times(self) -> np.ndarray:
        return self.pay_times

    def value(self, m: CrossCurrencyModel, p: Paths, k: int) -> np.ndarray:
        t = p.times[k]
        rem = self.pay_times[self.pay_times > t + TIME_TOL]
        if len(rem) == 0:
            return np.zeros(p.n)
        Pd = m.zcbs("USD", p, k, rem)
        Pf = m.zcbs("GBP", p, k, rem)
        usd = self.notional_usd * (self.rate_usd * Pd.sum(axis=0) + Pd[-1])
        gbp = self.notional_gbp * (self.rate_gbp * Pf.sum(axis=0) + Pf[-1])
        return _sign(self.receive_usd) * (usd - m.fx(p, k) * gbp)


@dataclass
class NettingSet:
    trades: list
    names: list = field(default_factory=list)

    def __post_init__(self):
        if not self.names:
            self.names = [t.name for t in self.trades]

    @property
    def horizon(self) -> float:
        return float(max(np.max(t.event_times) for t in self.trades))

    def event_times(self) -> np.ndarray:
        return np.unique(np.concatenate([t.event_times for t in self.trades]))
