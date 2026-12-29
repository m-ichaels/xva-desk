"""Two-currency Hull-White model with lognormal FX, simulated exactly under the domestic (USD) measure.

Domestic (USD) and foreign (GBP) short rates are Hull-White one-factor, each fitted to its own curve:
    r_d = phi_d + x_d,  dx_d = -a_d x_d dt + sigma_d dW_d
    r_f = phi_f + x_f,  dx_f = (-a_f x_f - rho_fX sigma_f sigma_X) dt + sigma_f dW_f      (quanto drift)
    dX / X = (r_d - r_f) dt + sigma_X dW_X,   X = USD per GBP,
with constant correlations between W_d, W_f and W_X. The state (x_d, int x_d, x_f, int x_f, sigma_X W_X) is
Gaussian, so each step is drawn exactly from its conditional mean and covariance: no time-discretisation error.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .hw import HullWhite

_GL_X, _GL_W = np.polynomial.legendre.leggauss(64)
TIME_TOL = 1e-9


@dataclass
class Paths:
    times: np.ndarray  # (n_t,), times[0] == 0
    x_d: np.ndarray  # (n_t, n) domestic Hull-White state
    i_d: np.ndarray  # int_0^t x_d
    x_f: np.ndarray  # foreign state (includes the quanto drift)
    i_f: np.ndarray  # int_0^t x_f
    w_x: np.ndarray  # sigma_X W_X(t)

    @property
    def n(self) -> int:
        return self.x_d.shape[1]

    def k(self, t: float) -> int:
        j = int(np.searchsorted(self.times, t - TIME_TOL))
        if j >= len(self.times) or abs(self.times[j] - t) > TIME_TOL:
            raise KeyError(f"time {t} is not on the simulation grid")
        return j


@dataclass
class CrossCurrencyModel:
    dom: HullWhite  # USD
    frn: HullWhite  # GBP
    fx0: float  # USD per GBP today
    fx_vol: float
    corr: np.ndarray  # 3x3 correlation of (W_d, W_f, W_X)
    quanto: bool = True  # False only to show that the validation detects a missing quanto drift

    def __post_init__(self):
        c = np.asarray(self.corr, float)
        if c.shape != (3, 3) or not np.allclose(c, c.T) or not np.allclose(np.diag(c), 1.0):
            raise ValueError("corr must be a 3x3 correlation matrix")
        if np.linalg.eigvalsh(c).min() <= 0:
            raise ValueError("corr must be positive definite")
        self.corr = c

    # ---- variants for bump-and-revalue ----------------------------------------------------------
    def bumped(self, *, dom_bp=0.0, frn_bp=0.0, fx_rel=0.0, fx_vol_abs=0.0) -> "CrossCurrencyModel":
        return replace(
            self,
            dom=self.dom.shifted(dom_bp) if dom_bp else self.dom,
            frn=self.frn.shifted(frn_bp) if frn_bp else self.frn,
            fx0=self.fx0 * (1.0 + fx_rel),
            fx_vol=self.fx_vol + fx_vol_abs,
        )

    # ---- exact transition -----------------------------------------------------------------------
    def quanto_drift(self) -> float:
        """Constant drift added to dx_f under the domestic measure: -rho_fX sigma_f sigma_X."""
        return -self.corr[1, 2] * self.frn.sigma * self.fx_vol if self.quanto else 0.0

    def step_cov(self, h: float) -> np.ndarray:
        """Covariance of the 5 noise terms over a step of length h, by 64-point Gauss-Legendre quadrature."""
        u = 0.5 * h * (_GL_X + 1.0)
        w = 0.5 * h * _GL_W
        ad, af = self.dom.a, self.frn.a
        kern = np.vstack(
            [
                np.exp(-ad * u),
                -np.expm1(-ad * u) / ad,
                np.exp(-af * u),
                -np.expm1(-af * u) / af,
                np.ones_like(u),
            ]
        )
        vol = np.array([self.dom.sigma, self.dom.sigma, self.frn.sigma, self.frn.sigma, self.fx_vol])
        bm = np.array([0, 0, 1, 1, 2])
        rho = self.corr[np.ix_(bm, bm)]
        integ = (kern * w) @ kern.T
        return rho * np.outer(vol, vol) * integ

    def simulate(self, times, n_paths: int, rng: np.random.Generator) -> Paths:
        t = np.asarray(times, float)
        if t[0] != 0.0:
            t = np.concatenate([[0.0], t])
        if np.any(np.diff(t) <= 0):
            raise ValueError("times must be increasing")
        n_t = len(t)
        out = {k: np.zeros((n_t, n_paths)) for k in ("x_d", "i_d", "x_f", "i_f", "w_x")}
        ad, af = self.dom.a, self.frn.a
        c = self.quanto_drift()
        chol_cache: dict = {}
        for j in range(1, n_t):
            h = t[j] - t[j - 1]
            key = round(h, 12)
            if key not in chol_cache:
                chol_cache[key] = np.linalg.cholesky(self.step_cov(h))
            L = chol_cache[key]
            eps = L @ rng.standard_normal((5, n_paths))
            ed, bd = np.exp(-ad * h), -np.expm1(-ad * h) / ad
            ef, bf = np.exp(-af * h), -np.expm1(-af * h) / af
            xd, xf = out["x_d"][j - 1], out["x_f"][j - 1]
            out["x_d"][j] = xd * ed + eps[0]
            out["i_d"][j] = out["i_d"][j - 1] + xd * bd + eps[1]
            out["x_f"][j] = xf * ef + c / af * (1.0 - ef) + eps[2]
            out["i_f"][j] = out["i_f"][j - 1] + xf * bf + c / af * (h - bf) + eps[3]
            out["w_x"][j] = out["w_x"][j - 1] + eps[4]
        return Paths(times=t, **out)

    # ---- quantities on the paths ----------------------------------------------------------------
    def discount(self, p: Paths, k: int) -> np.ndarray:
        """Domestic stochastic discount factor D_d(0, t_k) = exp(-int_0^t r_d)."""
        return np.exp(-self.dom.int_phi(p.times[k]) - p.i_d[k])

    def log_fx(self, p: Paths, k: int) -> np.ndarray:
        t = p.times[k]
        return (
            np.log(self.fx0)
            + self.dom.int_phi(t)
            - self.frn.int_phi(t)
            + p.i_d[k]
            - p.i_f[k]
            - 0.5 * self.fx_vol**2 * t
            + p.w_x[k]
        )

    def fx(self, p: Paths, k: int) -> np.ndarray:
        return np.exp(self.log_fx(p, k))

    def zcb(self, ccy: str, p: Paths, k: int, T: float) -> np.ndarray:
        t = p.times[k]
        if ccy == "USD":
            return self.dom.zcb(t, T, p.x_d[k])
        return self.frn.zcb(t, T, p.x_f[k])

    def zcbs(self, ccy: str, p: Paths, k: int, Ts) -> np.ndarray:
        """P(t_k, T) for several maturities at once: shape (len(Ts), n)."""
        t = p.times[k]
        hw, x = (self.dom, p.x_d[k]) if ccy == "USD" else (self.frn, p.x_f[k])
        Ts = np.asarray(Ts, float)
        return np.exp(hw.log_A(t, Ts)[:, None] - hw.B(t, Ts)[:, None] * x[None, :])

    def compounding(self, ccy: str, p: Paths, k0: int, k: int) -> np.ndarray:
        """exp(int_{t_k0}^{t_k} r(u) du): the overnight rate compounded from t_k0 to t_k along each path."""
        hw, i = (self.dom, p.i_d) if ccy == "USD" else (self.frn, p.i_f)
        return np.exp(hw.int_phi(p.times[k]) - hw.int_phi(p.times[k0]) + i[k] - i[k0])

    def hw(self, ccy: str) -> HullWhite:
        return self.dom if ccy == "USD" else self.frn
