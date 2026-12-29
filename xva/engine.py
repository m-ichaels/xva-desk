"""Monte Carlo exposure and XVA on a netting set: EE, ENE, PFE, collateral, CVA, DVA, FCA and FBA.

Every number comes with its Monte Carlo standard error: each XVA is a mean over paths of a pathwise sum,
so its standard error is the sample standard deviation over sqrt(N). Differences between two netting sets
(incremental XVA) or two markets (sensitivities) use the same paths, and their errors come from the pathwise
differences (common random numbers).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .credit import HazardCurve
from .model import CrossCurrencyModel

MPOR_10BD = 14.0 / 365.0  # 10 business days of margin period of risk, as 14 calendar days


@dataclass
class CSA:
    """Two-way variation margin with a symmetric threshold. The collateral at t is set from the value one margin
    period of risk earlier; the margin period is the run's `mpor` (10 business days by default)."""

    threshold: float = 0.0


@dataclass
class Credit:
    cpty: HazardCurve
    own: HazardCurve
    recovery_cpty: float = 0.4
    recovery_own: float = 0.4
    funding_spread: float = 0.005  # unsecured funding spread over OIS, decimal


def exposure_dates(horizon: float, per_year: int = 12, payment_times=(), mpor: float = 0.0) -> np.ndarray:
    """Month-end exposure dates, adjusted around payment dates when there is a margin period of risk.

    Under the classical margin model both parties keep paying trade flows during the margin period, so for
    t in (T, T + mpor) after a payment date T the collateral still reflects the pre-payment value: exposure spikes
    for one margin period (Andersen, Pykhtin, and Sokol 2017). A month-end that falls on a payment date moves to the
    day before it, and a date one day before the end of the spike window is added, so that with right-point
    weights the spike carries its true width rather than a month.
    """
    n = int(round(horizon * per_year))
    t = np.arange(1, n + 1) / per_year
    pays = np.unique(np.asarray(payment_times, float))
    if mpor <= 0 or len(pays) == 0:
        return t
    eps = 1.0 / 365.0
    on_pay = np.isclose(t[:, None], pays[None, :], atol=1e-9).any(axis=1)
    t = np.where(on_pay, t - eps, t)
    return np.unique(np.round(np.concatenate([t, pays + mpor - eps]), 10))


def simulation_grid(exp_times, mpor: float, event_times) -> np.ndarray:
    pts = np.concatenate([exp_times, np.asarray(exp_times) - mpor, event_times])
    pts = pts[pts > 1e-12]
    return np.unique(np.round(pts, 10))


@dataclass
class Cube:
    exp_times: np.ndarray  # (E,)
    disc: np.ndarray  # (E, n) D_d(0, t)
    values: np.ndarray  # (K, E, n) trade values in USD at t
    lagged: np.ndarray  # (K, E, n) trade values in USD at t - mpor


def simulate_cube(model: CrossCurrencyModel, trades, exp_times, mpor: float, n_paths: int, rng) -> Cube:
    exp_times = np.asarray(exp_times, float)
    if mpor > 0 and exp_times[0] - mpor <= 0:
        raise ValueError("the first exposure date must come after one margin period of risk")
    events = np.concatenate([t.event_times for t in trades])
    grid = simulation_grid(exp_times, mpor, events)
    p = model.simulate(grid, n_paths, rng)
    E, K = len(exp_times), len(trades)
    disc = np.empty((E, n_paths))
    values = np.empty((K, E, n_paths))
    lagged = np.empty((K, E, n_paths))
    for e, t in enumerate(exp_times):
        k = p.k(round(t, 10))
        disc[e] = model.discount(p, k)
        kl = p.k(round(t - mpor, 10)) if mpor > 0 else k
        for j, tr in enumerate(trades):
            values[j, e] = tr.value(model, p, k)
            lagged[j, e] = tr.value(model, p, kl) if mpor > 0 else values[j, e]
    return Cube(exp_times, disc, values, lagged)


def collateralised(v: np.ndarray, v_lag: np.ndarray, csa: CSA | None):
    """Positive and negative exposure after collateral. C = (V_lag - H)^+ - (-V_lag - H)^+ (received > 0)."""
    if csa is None:
        return np.maximum(v, 0.0), np.maximum(-v, 0.0)
    h = csa.threshold
    c = np.maximum(v_lag - h, 0.0) - np.maximum(-v_lag - h, 0.0)
    return np.maximum(v - c, 0.0), np.maximum(c - v, 0.0)


@dataclass
class Weights:
    """Default-probability and funding weights on the exposure grid."""

    dpd_c: np.ndarray
    dpd_b: np.ndarray
    fund: np.ndarray
    lgd_c: float
    lgd_b: float

    @classmethod
    def build(cls, exp_times, credit: Credit) -> "Weights":
        t = np.concatenate([[0.0], exp_times])
        sc, sb = credit.cpty.survival(t), credit.own.survival(t)
        return cls(
            dpd_c=sc[:-1] - sc[1:],
            dpd_b=sb[:-1] - sb[1:],
            fund=credit.funding_spread * sc[1:] * sb[1:] * np.diff(t),
            lgd_c=1.0 - credit.recovery_cpty,
            lgd_b=1.0 - credit.recovery_own,
        )


@dataclass
class Config:
    """A netting set as weights on the simulated trades, with or without a CSA."""

    name: str
    weights: np.ndarray
    csa: CSA | None = None
    keep_paths: bool = False  # keep the exposure distribution for PFE
    allocate: bool = False  # Euler allocation of CVA to trades (uncollateralised only)


@dataclass
class ConfigResult:
    name: str
    exp_times: np.ndarray
    path_cva: list = field(default_factory=list)
    path_dva: list = field(default_factory=list)
    path_fca: list = field(default_factory=list)
    path_fba: list = field(default_factory=list)
    path_alloc: list = field(default_factory=list)  # (K, n) per block
    sum_ee: np.ndarray | None = None
    sum2_ee: np.ndarray | None = None
    sum_ene: np.ndarray | None = None
    sum_dee: np.ndarray | None = None
    sum_dene: np.ndarray | None = None
    sum2_dee: np.ndarray | None = None
    sum2_dene: np.ndarray | None = None
    n: int = 0
    exposures: list = field(default_factory=list)  # float32 (E, n) blocks

    def _cat(self, name):
        return np.concatenate(getattr(self, name), axis=-1)

    @staticmethod
    def _mean_se(x):
        return float(x.mean()), float(x.std(ddof=1) / np.sqrt(x.size))

    def cva(self):
        return self._mean_se(self._cat("path_cva"))

    def dva(self):
        return self._mean_se(self._cat("path_dva"))

    def fca(self):
        return self._mean_se(self._cat("path_fca"))

    def fba(self):
        return self._mean_se(self._cat("path_fba"))

    def ee(self):
        m = self.sum_ee / self.n
        se = np.sqrt(np.maximum(self.sum2_ee / self.n - m**2, 0.0) / (self.n - 1))
        return m, se

    def ene(self):
        return -self.sum_ene / self.n

    def _profile(self, s1, s2):
        m = s1 / self.n
        return m, np.sqrt(np.maximum(s2 / self.n - m**2, 0.0) / (self.n - 1))

    def discounted_ee(self):
        """E[D(0,t) max(V,0)] with its standard error: the EPE that enters CVA."""
        return self._profile(self.sum_dee, self.sum2_dee)

    def discounted_ene(self):
        """E[D(0,t) max(-V,0)] with its standard error (the negative exposure, as a positive number)."""
        return self._profile(self.sum_dene, self.sum2_dene)

    def pfe(self, q: float = 0.975):
        """Quantile of the exposure at each date, with a distribution-free 95% interval from order statistics."""
        x = np.sort(self._cat("exposures").astype(np.float64), axis=1)
        n = x.shape[1]
        j = q * n
        half = 1.96 * np.sqrt(n * q * (1.0 - q))
        lo, hi = int(np.floor(j - half)), int(np.ceil(j + half))
        return np.quantile(x, q, axis=1), x[:, max(lo, 0)], x[:, min(hi, n - 1)]

    def allocation(self):
        a = self._cat("path_alloc")
        return a.mean(axis=1), a.std(axis=1, ddof=1) / np.sqrt(a.shape[1])


def accumulate(cube: Cube, cfg: Config, w: Weights, res: ConfigResult) -> None:
    v = np.tensordot(cfg.weights, cube.values, axes=1)
    vl = np.tensordot(cfg.weights, cube.lagged, axes=1)
    pos, neg = collateralised(v, vl, cfg.csa)
    d = cube.disc
    dpos, dneg = d * pos, d * neg
    res.path_cva.append(w.lgd_c * (w.dpd_c @ dpos))
    res.path_dva.append(w.lgd_b * (w.dpd_b @ dneg))
    res.path_fca.append(w.fund @ dpos)
    res.path_fba.append(w.fund @ dneg)
    if cfg.allocate:
        ind = (v > 0.0) * d  # (E, n)
        contrib = cfg.weights[:, None, None] * cube.values * ind[None]
        res.path_alloc.append(w.lgd_c * np.einsum("e,ken->kn", w.dpd_c, contrib))
    if res.sum_ee is None:
        E = len(cube.exp_times)
        res.sum_ee, res.sum2_ee, res.sum_ene = np.zeros(E), np.zeros(E), np.zeros(E)
        res.sum_dee, res.sum_dene = np.zeros(E), np.zeros(E)
        res.sum2_dee, res.sum2_dene = np.zeros(E), np.zeros(E)
    res.sum_ee += pos.sum(axis=1)
    res.sum2_ee += (pos**2).sum(axis=1)
    res.sum_ene += neg.sum(axis=1)
    res.sum_dee += dpos.sum(axis=1)
    res.sum_dene += dneg.sum(axis=1)
    res.sum2_dee += (dpos**2).sum(axis=1)
    res.sum2_dene += (dneg**2).sum(axis=1)
    res.n += v.shape[1]
    if cfg.keep_paths:
        res.exposures.append(pos.astype(np.float32))


def run(
    model: CrossCurrencyModel,
    trades,
    configs,
    credit: Credit,
    exp_times,
    n_paths: int,
    seed: int,
    block: int = 10_000,
    mpor: float = MPOR_10BD,
) -> dict:
    """Simulate `n_paths` paths in blocks and evaluate every configuration on the same paths."""
    if mpor <= 0 and any(c.csa is not None for c in configs):
        raise ValueError("a collateralised configuration needs a positive margin period of risk")
    exp_times = np.asarray(exp_times, float)
    w = Weights.build(exp_times, credit)
    out = {c.name: ConfigResult(c.name, exp_times) for c in configs}
    n_blocks = int(np.ceil(n_paths / block))
    seeds = np.random.SeedSequence(seed).spawn(n_blocks)
    done = 0
    for b in range(n_blocks):
        nb = min(block, n_paths - done)
        cube = simulate_cube(model, trades, exp_times, mpor, nb, np.random.default_rng(seeds[b]))
        for c in configs:
            accumulate(cube, c, w, out[c.name])
        done += nb
    return out


def diff_se(a: ConfigResult, b: ConfigResult, what: str = "cva"):
    """Mean and standard error of a - b for one XVA on the same paths."""
    x = a._cat(f"path_{what}") - b._cat(f"path_{what}")
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(x.size))
