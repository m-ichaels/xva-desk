"""Hull-White one-factor model fitted exactly to a zero curve, with closed-form bond and swaption prices.

r(t) = x(t) + phi(t),  dx = -a x dt + sigma dW,  x(0) = 0 (Brigo and Mercurio 2006, section 3.3).
phi is chosen so that the model reprices the input curve, which gives

    P(t,T) = P(0,T)/P(0,t) * exp(0.5 [V(t,T) - V(0,T) + V(0,t)] - B(t,T) x(t)),
    exp(-int_0^t phi(u) du) = P(0,t) exp(-0.5 V(0,t)),

with B(t,T) = (1 - e^{-a(T-t)})/a and V(t,T) the variance of int_t^T x(u) du given x(t).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from .curves import ZeroCurve


@dataclass
class HullWhite:
    a: float
    sigma: float
    curve: ZeroCurve

    def __post_init__(self):
        if self.a <= 0 or self.sigma <= 0:
            raise ValueError("a and sigma must be positive")

    # ---- deterministic functions ----------------------------------------------------------------
    def B(self, t, T):
        return -np.expm1(-self.a * (np.asarray(T, float) - np.asarray(t, float))) / self.a

    def B2(self, tau):
        """(1 - e^{-2 a tau}) / (2a): Var x(t) = sigma^2 B2(t)."""
        return -np.expm1(-2.0 * self.a * np.asarray(tau, float)) / (2.0 * self.a)

    def V(self, t, T):
        """Variance of int_t^T x(u) du given x(t): sigma^2/a^2 [tau - 2 B(tau) + B2(tau)]."""
        tau = np.asarray(T, float) - np.asarray(t, float)
        a = self.a
        return self.sigma**2 / a**2 * (tau - 2.0 * self.B(0.0, tau) + self.B2(tau))

    def var_x(self, t):
        return self.sigma**2 * self.B2(t)

    def int_phi(self, t):
        """int_0^t phi(u) du = -ln P(0,t) + 0.5 V(0,t)."""
        return -self.curve.log_df(t) + 0.5 * self.V(0.0, t)

    def log_A(self, t, T):
        return (
            self.curve.log_df(T)
            - self.curve.log_df(t)
            + 0.5 * (self.V(t, T) - self.V(0.0, T) + self.V(0.0, t))
        )

    def zcb(self, t, T, x):
        """P(t,T) given the state x(t) (scalar t and T, array x)."""
        return np.exp(self.log_A(t, T) - self.B(t, T) * x)

    # ---- options --------------------------------------------------------------------------------
    def _sigma_p(self, T, S):
        return self.sigma * np.sqrt(self.B2(T)) * self.B(T, S)

    def zbp(self, T, S, K):
        """Time-0 price of a European put, expiry T, on the zero-coupon bond maturing at S > T, strike K."""
        PT, PS = self.curve.df(T), self.curve.df(S)
        sp = self._sigma_p(T, S)
        h = np.log(PS / (PT * K)) / sp + 0.5 * sp
        return K * PT * norm.cdf(-h + sp) - PS * norm.cdf(-h)

    def zbc(self, T, S, K):
        PT, PS = self.curve.df(T), self.curve.df(S)
        sp = self._sigma_p(T, S)
        h = np.log(PS / (PT * K)) / sp + 0.5 * sp
        return PS * norm.cdf(h) - K * PT * norm.cdf(h - sp)

    def swaption(self, expiry: float, pay_times, accruals, fixed_rate: float, payer: bool) -> float:
        """European swaption on an OIS swap starting at `expiry`, unit notional, by Jamshidian's decomposition.

        At the start date the floating leg is worth par, so the payer swap is worth 1 - sum_j c_j P(T0,T_j) with
        c_j = K tau_j (+1 at the last date): a payer swaption is a put on that coupon bond struck at 1.
        """
        pay_times = np.asarray(pay_times, float)
        c = fixed_rate * np.asarray(accruals, float)
        c[-1] += 1.0

        def bond(x):
            return float(np.sum(c * self.zcb(expiry, pay_times, x)))

        lo, hi = -1.0, 1.0
        while bond(lo) < 1.0:
            lo *= 2.0
        while bond(hi) > 1.0:
            hi *= 2.0
        x_star = brentq(lambda x: bond(x) - 1.0, lo, hi, xtol=1e-14, rtol=1e-14, maxiter=200)
        strikes = self.zcb(expiry, pay_times, x_star)
        if payer:
            return float(np.sum(c * self.zbp(expiry, pay_times, strikes)))
        return float(np.sum(c * self.zbc(expiry, pay_times, strikes)))

    def shifted(self, bp: float) -> "HullWhite":
        return HullWhite(self.a, self.sigma, self.curve.shifted(bp))

    def with_curve(self, curve: ZeroCurve) -> "HullWhite":
        return HullWhite(self.a, self.sigma, curve)
