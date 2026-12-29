"""Default probabilities: piecewise-constant hazard rates bootstrapped from CDS par spreads.

Free CDS quotes are scarce, so spreads are inputs (flat by tenor unless given otherwise) and the results report
their sensitivity. Premium legs pay quarterly with accrued premium on default; the protection leg pays 1 - R at
default; both are integrated on a weekly grid on the USD discount curve.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from .curves import ZeroCurve

STEPS_PER_YEAR = 52


@dataclass
class HazardCurve:
    knots: np.ndarray  # right ends of the hazard intervals, increasing
    hazards: np.ndarray  # constant hazard on (knot_{i-1}, knot_i]; the last one is extended flat

    def cum_hazard(self, t):
        t = np.asarray(t, float)
        edges = np.concatenate([[0.0], self.knots])
        lam = self.hazards
        out = np.zeros_like(t)
        for i in range(len(lam)):
            lo = edges[i]
            hi = edges[i + 1] if i < len(lam) - 1 else np.inf
            out = out + lam[i] * np.clip(np.minimum(t, hi) - lo, 0.0, None)
        return out

    def survival(self, t):
        return np.exp(-self.cum_hazard(t))


def cds_legs(maturity: float, hazard: HazardCurve, disc: ZeroCurve, recovery: float):
    """(risky annuity per unit spread incl. accrued on default, protection leg value) for a CDS from today."""
    n = int(round(maturity * STEPS_PER_YEAR))
    u = np.linspace(0.0, maturity, n + 1)
    s = hazard.survival(u)
    mid = 0.5 * (u[1:] + u[:-1])
    dpd = s[:-1] - s[1:]
    df_mid = disc.df(mid)
    protection = (1.0 - recovery) * np.sum(df_mid * dpd)
    q = int(round(maturity * 4))
    pay = np.arange(1, q + 1) / 4.0
    annuity = np.sum(0.25 * disc.df(pay) * hazard.survival(pay))
    period_start = np.floor(mid * 4.0 + 1e-12) / 4.0
    accrued = np.sum((mid - period_start) * df_mid * dpd)
    return annuity + accrued, protection


def bootstrap_hazard(tenors, spreads, disc: ZeroCurve, recovery: float) -> HazardCurve:
    """Piecewise-constant hazards such that every CDS (tenor, par spread in decimal) prices to zero."""
    tenors = np.asarray(tenors, float)
    spreads = np.asarray(spreads, float)
    lams: list[float] = []
    for i, (T, s) in enumerate(zip(tenors, spreads)):

        def pv(lam, i=i, T=T, s=s):
            hc = HazardCurve(tenors[: i + 1], np.array(lams + [lam]))
            ann, prot = cds_legs(T, hc, disc, recovery)
            return prot - s * ann

        lams.append(brentq(pv, 1e-10, 5.0, xtol=1e-15, rtol=1e-14))
    return HazardCurve(tenors.copy(), np.array(lams))


def flat_cds_curve(spread_bp: float, disc: ZeroCurve, recovery: float = 0.4, tenors=(1, 3, 5, 7, 10)) -> HazardCurve:
    return bootstrap_hazard(tenors, np.full(len(tenors), spread_bp * 1e-4), disc, recovery)
