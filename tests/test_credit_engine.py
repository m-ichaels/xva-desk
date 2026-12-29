"""CDS bootstrap, collateral algebra, XVA aggregation identities and exposure against closed forms."""
import numpy as np
import pytest

from xva import analysis
from xva.credit import HazardCurve, bootstrap_hazard, cds_legs, flat_cds_curve
from xva.engine import CSA, Config, Credit, collateralised, run
from xva.products import FXForward, Swap

Z = 4.0


def test_cds_bootstrap_reprices(usd_curve):
    tenors = np.array([1, 3, 5, 7, 10.0])
    spreads = np.array([60, 85, 110, 125, 140]) * 1e-4
    hc = bootstrap_hazard(tenors, spreads, usd_curve, 0.4)
    for T, s in zip(tenors, spreads):
        ann, prot = cds_legs(T, hc, usd_curve, 0.4)
        assert abs(prot - s * ann) < 1e-13
    assert np.all(np.diff(hc.survival(np.linspace(0, 12, 50))) < 0)


def test_flat_spread_credit_triangle(usd_curve):
    hc = flat_cds_curve(100.0, usd_curve, 0.4)
    assert np.allclose(hc.hazards, 0.01 / 0.6, rtol=0.01)  # lambda ~ s / (1 - R)
    assert np.ptp(hc.hazards) < 1e-3 * hc.hazards.mean()  # flat to 0.1%


def test_hazard_curve_survival_is_piecewise_exponential():
    hc = HazardCurve(np.array([1.0, 3.0]), np.array([0.01, 0.03]))
    assert np.isclose(hc.survival(0.5), np.exp(-0.005))
    assert np.isclose(hc.survival(2.0), np.exp(-0.01 - 0.03))
    assert np.isclose(hc.survival(5.0), np.exp(-0.01 - 0.06 - 0.06))  # last hazard extended flat


def test_collateral_closed_form_brownian():
    """Zero threshold, MtM a Brownian motion: E[(V(t) - V(t - d))^+] = s sqrt(d / 2 pi)."""
    rng = np.random.default_rng(3)
    s, d, n = 2e6, 14 / 365, 400_000
    v_lag = s * np.sqrt(1.0) * rng.standard_normal(n)
    v = v_lag + s * np.sqrt(d) * rng.standard_normal(n)
    pos, neg = collateralised(v, v_lag, CSA(threshold=0.0))
    exact = s * np.sqrt(d / (2 * np.pi))
    assert abs(pos.mean() - exact) < Z * pos.std() / np.sqrt(n)
    assert abs(neg.mean() - exact) < Z * neg.std() / np.sqrt(n)


def test_collateral_bounds():
    rng = np.random.default_rng(4)
    v, v_lag = rng.normal(0, 5e6, 10_000), rng.normal(0, 5e6, 10_000)
    unc, _ = collateralised(v, v_lag, None)
    for h in (0.0, 1e6, 1e7):
        pos, _ = collateralised(v, v_lag, CSA(threshold=h))
        c = np.maximum(v_lag - h, 0) - np.maximum(-v_lag - h, 0)
        # collateral received never adds exposure; collateral posted adds at most what was posted
        assert np.all(pos <= unc + np.maximum(-c, 0) + 1e-9)
        assert np.all(pos[c >= 0] <= unc[c >= 0] + 1e-9)
    pos, _ = collateralised(v, v_lag, CSA(threshold=np.inf))
    assert np.array_equal(pos, unc)


@pytest.fixture(scope="module")
def small_run(model, usd_curve):
    d, f, x0 = model.dom.curve, model.frn.curve, model.fx0
    trades = [Swap("GBP", 1e8, f.par_swap_rate(5), 5, True), Swap("USD", 1e8, d.par_swap_rate(5), 5, False),
              FXForward(-3e7, x0 * f.df(2.0) / d.df(2.0), 2.0)]
    credit = Credit(flat_cds_curve(150, usd_curve), flat_cds_curve(60, usd_curve), funding_spread=0.005)
    t = np.arange(1, 61) / 12.0
    cfgs = [Config("all", np.ones(3), allocate=True), Config("two", np.array([1.0, 1.0, 0.0])),
            Config("zero_extra", np.array([1.0, 1.0, 0.0]) + 0.0), Config("csa", np.ones(3), CSA(threshold=0.0))]
    res = run(model, trades, cfgs, credit, t, 6_000, 9, block=2_500)
    return trades, credit, t, res


def test_euler_allocation_adds_up(small_run):
    _, _, _, res = small_run
    alloc, _ = res["all"].allocation()
    assert np.isclose(alloc.sum(), res["all"].cva()[0], rtol=1e-12)


def test_identical_sets_have_zero_incremental_and_cva_formula(small_run):
    trades, credit, t, res = small_run
    from xva.engine import diff_se

    inc, se = diff_se(res["zero_extra"], res["two"])
    assert inc == 0.0 and se == 0.0
    # CVA = LGD * sum_i EE*(t_i) dPD_i with EE* the discounted expected exposure
    dee, _ = res["all"].discounted_ee()
    sc = credit.cpty.survival(np.r_[0.0, t])
    assert np.isclose(res["all"].cva()[0], 0.6 * np.sum(dee * (sc[:-1] - sc[1:])), rtol=1e-10)
    # zero-threshold margin with a 10-day lag removes most of the exposure
    assert res["csa"].cva()[0] < 0.5 * res["all"].cva()[0]


def test_fx_forward_epe_matches_black(model, usd_curve):
    fwd = FXForward(5e7, model.fx0 * model.frn.curve.df(1.5) / model.dom.curve.df(1.5) * 1.02, 1.5)
    credit = Credit(flat_cds_curve(100, usd_curve), flat_cds_curve(50, usd_curve))
    t = np.array([0.25, 0.75, 1.25])
    r = run(model, [fwd], [Config("f", np.ones(1))], credit, t, 40_000, 21, mpor=0.0)["f"]
    dee, se = r.discounted_ee()
    dene, se_n = r.discounted_ene()
    for i, ti in enumerate(t):
        epe, ene = analysis.fx_forward_epe(model, fwd, ti)
        assert abs(dee[i] - epe) < Z * se[i]
        assert abs(dene[i] - ene) < Z * se_n[i]


def test_fx_forward_variance_reduces_to_fx_vol_without_rate_vol(model):
    from dataclasses import replace

    from xva.hw import HullWhite

    m0 = replace(model, dom=HullWhite(model.dom.a, 1e-12, model.dom.curve),
                 frn=HullWhite(model.frn.a, 1e-12, model.frn.curve))
    assert np.isclose(analysis.fx_forward_variance(m0, 0.8, 2.0), model.fx_vol**2 * 0.8, rtol=1e-9)


def test_swap_epe_matches_jamshidian(model, usd_curve):
    f = model.frn.curve
    sw = Swap("GBP", 1e8, f.par_swap_rate(6) + 0.001, 6, receive_fixed=True)
    credit = Credit(flat_cds_curve(100, usd_curve), flat_cds_curve(50, usd_curve))
    t = np.arange(1.0, 6.0)
    r = run(model, [sw], [Config("s", np.ones(1))], credit, t, 40_000, 22, mpor=0.0)["s"]
    dee, se = r.discounted_ee()
    dene, se_n = r.discounted_ene()
    for i, ti in enumerate(t):
        epe, ene = analysis.swap_epe(model, sw, ti)
        assert abs(dee[i] - epe) < Z * se[i], (ti, dee[i], epe)
        assert abs(dene[i] - ene) < Z * se_n[i], (ti, dene[i], ene)
