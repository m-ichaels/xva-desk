"""Curves and Hull-White closed forms against independent numerical integration."""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from xva.curves import ZeroCurve, par_bond_price, treasury_zero_curve
from xva.hw import HullWhite


def test_zero_curve_nodes_and_extrapolation():
    c = ZeroCurve([1.0, 2.0, 5.0], [0.04, 0.045, 0.05])
    assert np.allclose(c.zero([1.0, 2.0, 5.0]), [0.04, 0.045, 0.05])
    assert c.df(0.0) == 1.0
    f_last = (0.05 * 5 - 0.045 * 2) / 3
    assert np.isclose(c.log_df(7.0), -0.25 - f_last * 2.0)  # last forward held flat


def test_treasury_bootstrap_reprices_par_bonds():
    tenors = np.array([1 / 12, 0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30])
    par = np.array([4.31, 4.40, 4.60, 4.73, 4.81, 4.81, 4.82, 4.89, 4.99, 5.41, 5.38]) / 100
    c = treasury_zero_curve(tenors, par)
    for T, y in zip(tenors, par):
        if T > 1:
            assert abs(par_bond_price(c, y, T) - 1.0) < 1e-12
        else:  # bills: zero-coupon, semi-annual compounding
            assert np.isclose(c.df(T), (1 + y / 2) ** (-2 * T), rtol=0, atol=1e-14)


def test_V_matches_integral():
    hw = HullWhite(0.07, 0.01, ZeroCurve([1, 30.0], [0.04, 0.04]))
    for t, T in [(0.0, 1.0), (0.0, 10.0), (2.0, 9.5), (5.0, 30.0)]:
        num = hw.sigma**2 * quad(lambda u: float(hw.B(u, T)) ** 2, t, T)[0]
        assert np.isclose(hw.V(t, T), num, rtol=1e-10)


def test_bond_formula_at_zero_and_option_parity(usd_curve):
    hw = HullWhite(0.03, 0.009, usd_curve)
    T = np.array([0.5, 1, 5, 10, 30.0])
    assert np.allclose(hw.zcb(0.0, T, 0.0), usd_curve.df(T), rtol=1e-14)
    for K in (0.7, 0.8, 0.9):
        c, p = hw.zbc(2.0, 7.0, K), hw.zbp(2.0, 7.0, K)
        assert np.isclose(c - p, usd_curve.df(7.0) - K * usd_curve.df(2.0), rtol=0, atol=1e-14)


def _swaption_by_quadrature(hw, T0, pays, K, payer):
    """P(0,T0) E^{T0}[payoff(x(T0))], x(T0) ~ N(-M, v) under the T0-forward measure, by adaptive quadrature
    split at the exercise boundary; M and v by quadrature of the drift and the variance."""
    a, s = hw.a, hw.sigma
    M = s**2 * quad(lambda u: np.exp(-a * (T0 - u)) * float(hw.B(u, T0)), 0, T0)[0]
    v = s**2 * quad(lambda u: np.exp(-2 * a * (T0 - u)), 0, T0)[0]
    c = np.full(len(pays), K)
    c[-1] += 1.0

    def bond(x):
        return float(np.sum(c * np.exp(hw.log_A(T0, pays) - hw.B(T0, pays) * x)))

    def dens(x):
        return np.exp(-0.5 * (x + M) ** 2 / v) / np.sqrt(2 * np.pi * v)

    x_star = brentq(lambda x: bond(x) - 1.0, -1.0, 1.0, xtol=1e-15)
    sd = np.sqrt(v)
    if payer:  # the coupon bond falls as x rises: exercise for x > x*
        val = quad(lambda x: (1 - bond(x)) * dens(x), x_star, -M + 14 * sd, epsabs=1e-14, epsrel=1e-12)[0]
    else:
        val = quad(lambda x: (bond(x) - 1) * dens(x), -M - 14 * sd, x_star, epsabs=1e-14, epsrel=1e-12)[0]
    return float(hw.curve.df(T0) * val)


def test_jamshidian_matches_quadrature(gbp_curve):
    hw = HullWhite(0.08, 0.011, gbp_curve)
    for T0, n in [(1.0, 9), (3.0, 7), (6.0, 4)]:
        pays = T0 + np.arange(1, n + 1, dtype=float)
        K = gbp_curve.par_swap_rate(T0 + n, 1, T0)
        for payer in (True, False):
            jam = hw.swaption(T0, pays, np.ones(n), K + 0.002 * (1 if payer else -1), payer)
            num = _swaption_by_quadrature(hw, T0, pays, K + 0.002 * (1 if payer else -1), payer)
            assert abs(jam - num) < 1e-9, (T0, payer, jam, num)
        # parity: payer - receiver = forward-starting swap value
        p = hw.swaption(T0, pays, np.ones(n), K, True)
        r = hw.swaption(T0, pays, np.ones(n), K, False)
        fwd = gbp_curve.df(T0) - gbp_curve.df(pays[-1]) - K * gbp_curve.df(pays).sum()
        assert abs(p - r - fwd) < 1e-12
