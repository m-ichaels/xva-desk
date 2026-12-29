"""The committed market data and the calibration built on it."""
import json

import numpy as np

from xva import calibrate, data
from xva.curves import par_bond_price


def test_sources_and_valuation_date():
    gbp, usd, fx = data.load_gbp(), data.load_usd_par(), data.load_fx()
    vd = data.valuation_date(gbp, usd, fx)
    assert str(vd.date()) == "2026-12-17"
    assert gbp.loc[vd].notna().sum() >= 100 and (gbp.loc[vd] > 0).all()
    prov = json.loads((data.DATA / "provenance.json").read_text(encoding="utf-8"))
    for name, rec in prov["derived"].items():
        assert rec["rows"] == len({"gbp_ois_spot.csv": gbp, "usd_treasury_par.csv": usd, "gbpusd.csv": fx}[name])
    for rec in prov["raw"].values():
        assert len(rec["sha256"]) == 64 and rec["bytes"] > 0
    # the Bank's spot rates are continuously compounded: they integrate its own forward curve
    chk = prov["gbp_compounding_check"]
    assert max(abs(x) for x in chk["continuous_bp"]) < 1.0 < min(abs(x) for x in chk["annual_bp"])


def test_usd_bootstrap_reprices_the_published_par_bonds():
    usd = data.load_usd_par()
    vd = data.valuation_date(data.load_gbp(), usd, data.load_fx())
    row = usd.loc[vd].dropna()
    c = data.usd_curve(usd, vd)
    for T, y in row.items():
        if T > 1:
            assert abs(par_bond_price(c, y, T) - 1.0) < 1e-12


def test_hull_white_fit_is_interior_and_close():
    gbp, usd = data.load_gbp(), data.load_usd_par()
    vd = data.valuation_date(gbp, usd, data.load_fx())
    for zeros in (calibrate.gbp_zero_history(gbp), calibrate.usd_zero_history(usd)):
        fit = calibrate.fit_hull_white(zeros, vd)
        assert not fit.at_bound and fit.n_obs == 252
        assert np.max(np.abs(fit.model_bp / fit.realised_bp - 1)) < 0.1  # within 10% at every tenor


def test_factor_projection_recovers_a_planted_factor():
    rng = np.random.default_rng(0)
    a = 0.05
    g = calibrate.loadings(a)
    dx = rng.normal(0, 0.001, 300)
    import pandas as pd

    z = pd.DataFrame(np.outer(dx, g), columns=calibrate.CAL_TENORS)
    assert np.allclose(calibrate.factor_moves(z, a), dx, atol=1e-15)


def test_pricer_zero_trade_and_signs():
    """The pricer charges nothing for a zero trade, and charges a book that is long GBP duration more for receiving
    fixed in USD than for paying fixed (USD and GBP rates are positively correlated)."""
    from xva import analysis, desk
    from xva.products import Swap

    mkt = desk.load_market()
    m, cr = mkt.model(), desk.credit(mkt)
    k = mkt.usd.par_swap_rate(7)
    zero = analysis.price_trade(m, mkt, cr, Swap("USD", 0.0, k, 7, True), 2_000, 1)
    for r in zero:
        assert r["standalone_cva"] == 0.0 and r["incremental_cva"] == 0.0 and r["incremental_fca"] == 0.0
    rec = analysis.price_trade(m, mkt, cr, Swap("USD", 1e8, k, 7, True), 4_000, 2)[0]
    pay = analysis.price_trade(m, mkt, cr, Swap("USD", 1e8, k, 7, False), 4_000, 2)[0]
    assert rec["incremental_cva"] > 0 > pay["incremental_cva"]
