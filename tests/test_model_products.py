"""The exact simulation: step covariances against closed forms; martingale (repricing) checks; trades at market."""
import numpy as np

from xva.engine import exposure_dates
from xva.products import CrossCurrencySwap, FXForward, Swap

Z = 4.0  # tolerance in standard errors for Monte Carlo checks


def test_step_covariance_closed_forms(model):
    h = 0.37
    S = model.step_cov(h)
    d, f = model.dom, model.frn
    ad, sd, sf, sx = d.a, d.sigma, f.sigma, model.fx_vol
    rho = model.corr
    Bd, B2d = float(d.B(0, h)), float(d.B2(h))
    assert np.isclose(S[0, 0], sd**2 * B2d, rtol=1e-12)
    assert np.isclose(S[1, 1], float(d.V(0, h)), rtol=1e-10)
    assert np.isclose(S[0, 1], sd**2 / ad * (Bd - B2d), rtol=1e-12)
    assert np.isclose(S[4, 4], sx**2 * h, rtol=1e-12)
    assert np.isclose(S[1, 4], rho[0, 2] * sd * sx * (h - Bd) / ad, rtol=1e-10)
    assert np.isclose(S[0, 2], rho[0, 1] * sd * sf * -np.expm1(-(ad + f.a) * h) / (ad + f.a), rtol=1e-12)
    assert np.all(np.linalg.eigvalsh(S) > 0)


def test_bonds_reprice_and_quanto_drift(model):
    grid = np.arange(1, 41) / 4.0
    p = model.simulate(grid, 40_000, np.random.default_rng(11))
    n = p.n
    for T in (0.25, 1.0, 5.0, 10.0):
        k = p.k(T)
        d = model.discount(p, k)
        assert abs(d.mean() - model.dom.curve.df(T)) < Z * d.std() / np.sqrt(n)
        dx = d * model.fx(p, k) / model.fx0
        assert abs(dx.mean() - model.frn.curve.df(T)) < Z * dx.std() / np.sqrt(n)
    # a GBP zero-coupon bond held in USD is a martingale only with the quanto drift on the GBP rate
    k = p.k(3.0)
    y = model.discount(p, k) * model.fx(p, k) * model.zcb("GBP", p, k, 10.0) / model.fx0
    assert abs(y.mean() - model.frn.curve.df(10.0)) < Z * y.std() / np.sqrt(n)
    y = model.discount(p, k) * model.zcb("USD", p, k, 10.0)
    assert abs(y.mean() - model.dom.curve.df(10.0)) < Z * y.std() / np.sqrt(n)
    # the state variance is exact at any step size
    assert np.isclose(p.x_d[k].var(), model.dom.var_x(3.0), rtol=0.03)


def _book(model):
    d, f, x0 = model.dom.curve, model.frn.curve, model.fx0
    return [
        Swap("GBP", 1e8, f.par_swap_rate(10), 10, True),
        Swap("USD", 1.5e8, d.par_swap_rate(5), 5, False),
        FXForward(-5e7, x0 * f.df(1.0) / d.df(1.0), 1.0),
        CrossCurrencySwap(7.5e7, 7.5e7 * x0, f.par_swap_rate(5), d.par_swap_rate(5), 5, False),
    ]


def _pv_of_flows_after(tr, t, model):
    """Today's value of a trade's cash flows after t, from the input curves alone."""
    d, f, x0 = model.dom.curve, model.frn.curve, model.fx0
    if isinstance(tr, Swap):
        c = d if tr.ccy == "USD" else f
        rem = tr.pay_times[tr.pay_times > t]
        v = tr.notional * (tr.fixed_rate * c.df(rem).sum() - (c.df(rem[0] - 1.0) - c.df(rem[-1])))
        return (1 if tr.receive_fixed else -1) * v * (x0 if tr.ccy == "GBP" else 1.0)
    if isinstance(tr, FXForward):
        T = tr.maturity
        return tr.notional_gbp * (x0 * f.df(T) - tr.strike * d.df(T)) if t < T else 0.0
    rem = tr.pay_times[tr.pay_times > t]
    usd = tr.notional_usd * (tr.rate_usd * d.df(rem).sum() + d.df(rem[-1]))
    gbp = tr.notional_gbp * (tr.rate_gbp * f.df(rem).sum() + f.df(rem[-1]))
    return (1 if tr.receive_usd else -1) * (usd - x0 * gbp)


def test_trades_at_market_and_martingale(model):
    """E[D(0,t) V(t)] equals today's value of the flows still to come, mid-period and between resets."""
    trades = _book(model)
    grid = np.unique(np.r_[np.arange(1, 11.0), 2.5, 0.6, 4.25])
    p = model.simulate(grid, 30_000, np.random.default_rng(5))
    for tr in trades:
        assert np.allclose(tr.value(model, p, 0), 0.0, atol=1e-6)  # struck at today's par rates
        for t in (0.6, 2.5, 4.25):
            k = p.k(t)
            y = model.discount(p, k) * tr.value(model, p, k)
            ref = _pv_of_flows_after(tr, t, model)
            assert abs(y.mean() - ref) < Z * y.std() / np.sqrt(p.n) + 1e-6, (tr, t, y.mean(), ref)


def test_swap_value_off_market_at_zero(model):
    c = model.dom.curve
    sw = Swap("USD", 1e6, 0.06, 7, receive_fixed=True)
    p = model.simulate([1.0, 2, 3, 4, 5, 6, 7], 10, np.random.default_rng(0))
    pays = np.arange(1, 8.0)
    expected = 1e6 * (0.06 * c.df(pays).sum() - (1 - c.df(7.0)))
    assert np.allclose(sw.value(model, p, 0), expected, rtol=1e-12)


def test_value_drops_by_the_payment_at_a_reset(model):
    """Just before a payment date the swap includes the coupon about to settle; at the date it does not.
    With (almost) no volatility the drop is the coupon fixed minus compounded floating, to O(rate x eps)."""
    from xva.hw import HullWhite
    from xva.model import CrossCurrencyModel

    quiet = CrossCurrencyModel(HullWhite(0.03, 1e-10, model.dom.curve), HullWhite(0.08, 1e-10, model.frn.curve),
                               model.fx0, 1e-10, model.corr)
    c = model.dom.curve
    for ccy in ("USD", "GBP"):
        sw = Swap(ccy, 1e6, 0.05, 3, receive_fixed=True)
        eps = 1e-6
        p = quiet.simulate([1.0 - eps, 1.0, 2.0, 3.0], 4, np.random.default_rng(1))
        before, after = sw.value(quiet, p, p.k(1.0 - eps)), sw.value(quiet, p, p.k(1.0))
        curve = c if ccy == "USD" else model.frn.curve
        coupon = 1e6 * (0.05 - (1.0 / curve.df(1.0) - 1.0))
        fx = quiet.fx(p, p.k(1.0)) if ccy == "GBP" else 1.0
        assert np.allclose(before - after, coupon * fx, rtol=0, atol=1.0)


def test_exposure_grid_brackets_margin_windows():
    t = exposure_dates(3.0, 12, [1.0, 2.0, 3.0], mpor=14 / 365)
    assert not np.any(np.isclose(t, 1.0)) and np.any(np.isclose(t, 1.0 - 1 / 365))
    assert np.any(np.isclose(t, 1.0 + 13 / 365))
    assert np.all(np.diff(t) > 0)
