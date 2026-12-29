"""Zero curves: continuously compounded zero rates, log-linear discount factors (piecewise-flat forwards).

The GBP curve is the Bank of England's OIS spot curve, already zero-coupon and continuously compounded.
The USD curve is bootstrapped from the Treasury par yield curve.
"""
from __future__ import annotations

import numpy as np


class ZeroCurve:
    """Discount curve on year fractions from the valuation date.

    ln P(0,T) is interpolated linearly between nodes (piecewise-flat instantaneous forwards), with
    P(0,0) = 1 and the last forward held flat beyond the last node.
    """

    def __init__(self, times, zero_rates, name: str = ""):
        t = np.asarray(times, float)
        z = np.asarray(zero_rates, float)
        if t.ndim != 1 or t.shape != z.shape or np.any(t <= 0):
            raise ValueError("times must be positive and match zero_rates")
        order = np.argsort(t)
        self.times = t[order]
        self.zeros = z[order]
        self.name = name
        self._t = np.concatenate([[0.0], self.times])
        self._lnp = np.concatenate([[0.0], -self.zeros * self.times])
        self._last_fwd = (self._lnp[-2] - self._lnp[-1]) / (self._t[-1] - self._t[-2])

    def log_df(self, T):
        T = np.asarray(T, float)
        out = np.interp(T, self._t, self._lnp)
        beyond = T > self._t[-1]
        if np.any(beyond):
            out = np.where(beyond, self._lnp[-1] - self._last_fwd * (T - self._t[-1]), out)
        return out

    def df(self, T):
        return np.exp(self.log_df(T))

    def zero(self, T):
        T = np.asarray(T, float)
        return -self.log_df(T) / T

    def shifted(self, bp: float) -> "ZeroCurve":
        """Parallel shift of every zero rate by `bp` basis points."""
        return ZeroCurve(self.times, self.zeros + bp * 1e-4, self.name)

    def tenor_shifted(self, tenors, shifts_bp) -> "ZeroCurve":
        """Shift zero rates by a piecewise-linear function of maturity through (tenors, shifts_bp), flat outside."""
        s = np.interp(self.times, np.asarray(tenors, float), np.asarray(shifts_bp, float))
        return ZeroCurve(self.times, self.zeros + s * 1e-4, self.name)

    def par_swap_rate(self, maturity: float, freq: int = 1, start: float = 0.0) -> float:
        """Par fixed rate of a swap whose floating leg is the curve's own overnight rate compounded (OIS)."""
        n = int(round((maturity - start) * freq))
        pay = start + np.arange(1, n + 1) / freq
        annuity = np.sum(self.df(pay) / freq)
        return float((self.df(start) - self.df(pay[-1])) / annuity)


def treasury_zero_curve(tenors, par_yields, name: str = "USD") -> ZeroCurve:
    """Bootstrap a zero curve from Treasury par yields (decimal, bond-equivalent, semi-annual).

    Maturities up to one year are bills, treated as zero-coupon with semi-annual compounding:
    P(T) = (1 + y/2)^(-2T). Beyond one year every 6-month point is a par bond with semi-annual coupons
    whose yield is interpolated linearly in maturity between the published points, so
    (y/2) * sum_k P(t_k) + P(T) = 1 is solved for P(T) in sequence.
    """
    tenors = np.asarray(tenors, float)
    par = np.asarray(par_yields, float)
    ok = ~np.isnan(par)
    tenors, par = tenors[ok], par[ok]
    order = np.argsort(tenors)
    tenors, par = tenors[order], par[order]

    bills = tenors <= 1.0 + 1e-9
    nodes_t = list(tenors[bills])
    nodes_p = list((1.0 + par[bills] / 2.0) ** (-2.0 * tenors[bills]))

    # the coupon dates 0.5 and 1.0 come from the bill part of the curve (log-linear in between)
    bill_curve = ZeroCurve(np.array(nodes_t), -np.log(np.array(nodes_p)) / np.array(nodes_t))
    grid = np.arange(1.5, tenors[-1] + 1e-9, 0.5)
    coupon_dfs = {0.5: float(bill_curve.df(0.5)), 1.0: float(bill_curve.df(1.0))}
    for T in grid:
        y = float(np.interp(T, tenors, par))
        prior = sum(coupon_dfs[k] for k in sorted(coupon_dfs) if k < T - 1e-9)
        p = (1.0 - y / 2.0 * prior) / (1.0 + y / 2.0)
        coupon_dfs[float(T)] = p
        nodes_t.append(float(T))
        nodes_p.append(p)
    nodes_t = np.array(nodes_t)
    nodes_p = np.array(nodes_p)
    return ZeroCurve(nodes_t, -np.log(nodes_p) / nodes_t, name)


def par_bond_price(curve: ZeroCurve, coupon: float, maturity: float) -> float:
    """Price of a semi-annual coupon bond (coupon decimal) off a zero curve, for bootstrap checks."""
    n = int(round(maturity * 2))
    t = np.arange(1, n + 1) / 2.0
    return float(coupon / 2.0 * curve.df(t).sum() + curve.df(maturity))
