"""Validation against closed forms, the headline XVA run, incremental pricing and sensitivities."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from . import desk
from .engine import CSA, Config, Credit, diff_se, exposure_dates, run
from .model import CrossCurrencyModel
from .products import FXForward, Swap

_GL_X, _GL_W = np.polynomial.legendre.leggauss(64)


# ---- closed forms ---------------------------------------------------------------------------------
def black(F, K, v, call: bool):
    """Undiscounted Black price with total standard deviation v."""
    d1 = (np.log(F / K) + 0.5 * v * v) / v
    d2 = d1 - v
    if call:
        return F * norm.cdf(d1) - K * norm.cdf(d2)
    return K * norm.cdf(-d2) - F * norm.cdf(-d1)


def fx_forward_variance(m: CrossCurrencyModel, t: float, T: float) -> float:
    """Var of ln F(t), F(t) = X(t) P_f(t,T) / P_d(t,T), with stochastic rates (64-point Gauss-Legendre)."""
    s = 0.5 * t * (_GL_X + 1.0)
    w = 0.5 * t * _GL_W
    bd, bf = m.dom.B(s, T), m.frn.B(s, T)
    sd, sf, sx = m.dom.sigma, m.frn.sigma, m.fx_vol
    c = m.corr
    f = (
        sd**2 * bd**2
        + sf**2 * bf**2
        + sx**2
        - 2 * c[0, 1] * sd * sf * bd * bf
        + 2 * c[0, 2] * sd * sx * bd
        - 2 * c[1, 2] * sf * sx * bf
    )
    return float(np.sum(w * f))


def fx_forward_epe(m: CrossCurrencyModel, fwd: FXForward, t: float):
    """(EPE, ENE) of an FX forward at t in today's USD: Black on the T-forward FX rate."""
    T = fwd.maturity
    F0 = m.fx0 * m.frn.curve.df(T) / m.dom.curve.df(T)
    v = np.sqrt(fx_forward_variance(m, t, T))
    pd_T = m.dom.curve.df(T)
    call = abs(fwd.notional_gbp) * pd_T * black(F0, fwd.strike, v, True)
    put = abs(fwd.notional_gbp) * pd_T * black(F0, fwd.strike, v, False)
    return (call, put) if fwd.notional_gbp > 0 else (put, call)


def swap_epe(m: CrossCurrencyModel, sw: Swap, t: float):
    """(EPE, ENE) of an OIS swap at a reset date t, in today's USD, by Jamshidian's swaption formula.

    A GBP swap's USD exposure E^USD[D_USD X max(V,0)] equals X(0) times the GBP-measure swaption price.
    """
    hw = m.hw(sw.ccy)
    rem = sw.pay_times[sw.pay_times > t + 1e-9]
    acc = np.full(len(rem), 1.0 / sw.freq)
    payer = hw.swaption(t, rem, acc, sw.fixed_rate, payer=True) * sw.notional
    receiver = hw.swaption(t, rem, acc, sw.fixed_rate, payer=False) * sw.notional
    scale = m.fx0 if sw.ccy == "GBP" else 1.0
    epe, ene = (receiver, payer) if sw.receive_fixed else (payer, receiver)
    return epe * scale, ene * scale


# ---- validation -----------------------------------------------------------------------------------
def validate_bonds(m: CrossCurrencyModel, n_paths: int, seed: int, horizon: float = 10.0):
    """E[D_d(0,t)] against P_d(0,t), and E[D_d(0,t) X(t)] / X(0) against P_f(0,t) (tests the quanto drift)."""
    grid = exposure_dates(horizon)
    p = m.simulate(grid, n_paths, np.random.default_rng(seed))
    rows = []
    for j, t in enumerate(grid, start=1):
        d = m.discount(p, j)
        dx = d * m.fx(p, j) / m.fx0
        for ccy, x, ref in (("USD", d, m.dom.curve.df(t)), ("GBP", dx, m.frn.curve.df(t))):
            mc, se = x.mean(), x.std(ddof=1) / np.sqrt(n_paths)
            rows.append(
                {
                    "ccy": ccy,
                    "t": float(t),
                    "mc": float(mc),
                    "se": float(se),
                    "curve": float(ref),
                    "z": float((mc - ref) / se),
                    "err_bp": float(-np.log(mc / ref) / t * 1e4),
                    "se_bp": float(se / mc / t * 1e4),
                }
            )
    return rows


def validate_exposures(m: CrossCurrencyModel, mkt: desk.Market, credit: Credit, n_paths: int, seed: int):
    """Single-trade EPE and ENE against closed forms; single-swap CVA against the swaption strip."""
    base = desk.netting_set(mkt)
    gbp_swap, usd_swap, fx_fwd = base[0], base[1], base[2]
    out = {"swaps": [], "fx_forward": []}

    # swaps at annual reset dates (no margin period of risk needed: uncollateralised)
    t_sw = np.arange(1.0, 10.0)
    cfgs = [Config("gbp", np.array([1.0, 0.0])), Config("usd", np.array([0.0, 1.0]))]
    res = run(m, [gbp_swap, usd_swap], cfgs, credit, t_sw, n_paths, seed, mpor=0.0)
    for key, sw in (("gbp", gbp_swap), ("usd", usd_swap)):
        r = res[key]
        dee, dee_se = r.discounted_ee()
        dene, dene_se = r.discounted_ene()
        for i, t in enumerate(t_sw):
            if t >= sw.maturity:
                continue
            epe, ene = swap_epe(m, sw, t)
            out["swaps"].append(
                {
                    "trade": sw.name,
                    "t": float(t),
                    "epe_mc": float(dee[i]),
                    "epe_se": float(dee_se[i]),
                    "epe_jamshidian": float(epe),
                    "epe_z": float((dee[i] - epe) / dee_se[i]),
                    "ene_mc": float(dene[i]),
                    "ene_se": float(dene_se[i]),
                    "ene_jamshidian": float(ene),
                    "ene_z": float((dene[i] - ene) / dene_se[i]),
                }
            )
    # single-swap CVA on the annual grid: MC against the swaption strip
    sc = credit.cpty.survival(np.concatenate([[0.0], t_sw]))
    epes = np.array([swap_epe(m, gbp_swap, t)[0] for t in t_sw])
    cva_strip = (1 - credit.recovery_cpty) * float(np.sum(epes * (sc[:-1] - sc[1:])))
    cva_mc, cva_se = res["gbp"].cva()
    out["swap_cva"] = {"trade": gbp_swap.name, "grid": "annual", "mc": cva_mc, "se": cva_se, "strip": cva_strip,
                       "z": (cva_mc - cva_strip) / cva_se}

    # FX forward at monthly dates before maturity
    t_fx = np.arange(1, 12) / 12.0
    res = run(m, [fx_fwd], [Config("fx", np.array([1.0]))], credit, t_fx, n_paths, seed + 1, mpor=0.0)
    dee, dee_se = res["fx"].discounted_ee()
    dene, dene_se = res["fx"].discounted_ene()
    for i, t in enumerate(t_fx):
        epe, ene = fx_forward_epe(m, fx_fwd, t)
        out["fx_forward"].append(
            {
                "trade": fx_fwd.name,
                "t": float(t),
                "epe_mc": float(dee[i]),
                "epe_se": float(dee_se[i]),
                "epe_black": float(epe),
                "epe_z": float((dee[i] - epe) / dee_se[i]),
                "ene_mc": float(dene[i]),
                "ene_se": float(dene_se[i]),
                "ene_black": float(ene),
                "ene_z": float((dene[i] - ene) / dene_se[i]),
            }
        )
    return out


def convergence(m, trades, credit, exp_times, ns, seed):
    w = np.ones(len(trades))
    rows = []
    for i, n in enumerate(ns):
        r = run(m, trades, [Config("base", w)], credit, exp_times, n, seed + 1000 + i, mpor=0.0)["base"]
        c, se = r.cva()
        rows.append({"n_paths": int(n), "cva": c, "se": se})
    return rows


# ---- headline -------------------------------------------------------------------------------------
def headline(m: CrossCurrencyModel, mkt: desk.Market, credit: Credit, n_paths: int, seed: int):
    base = desk.netting_set(mkt)
    cands = desk.candidates(mkt)
    trades = base + cands
    nb, K = len(base), len(base) + len(cands)
    wb = np.r_[np.ones(nb), np.zeros(len(cands))]
    e = np.eye(K)
    cfgs = [
        Config("uncollateralised", wb, None, keep_paths=True, allocate=True),
        Config("csa_threshold", wb, CSA(threshold=desk.CSA_THRESHOLD), keep_paths=True),
        Config("csa_zero_threshold", wb, CSA(threshold=0.0), keep_paths=True),
    ]
    cfgs += [Config(f"alone_{j}", e[j]) for j in range(nb)]
    for c in range(len(cands)):
        cfgs.append(Config(f"with_{c}", wb + e[nb + c]))
        cfgs.append(Config(f"cand_alone_{c}", e[nb + c]))
    exp_times = desk.grid(mkt)
    res = run(m, trades, cfgs, credit, exp_times, n_paths, seed)
    return trades, base, cands, exp_times, res


def incremental(res, cands):
    rows = []
    for c, tr in enumerate(cands):
        inc, inc_se = diff_se(res[f"with_{c}"], res["uncollateralised"], "cva")
        alone, alone_se = res[f"cand_alone_{c}"].cva()
        fca_inc, fca_se = diff_se(res[f"with_{c}"], res["uncollateralised"], "fca")
        rows.append(
            {
                "trade": tr.name,
                "incremental_cva": inc,
                "incremental_cva_se": inc_se,
                "standalone_cva": alone,
                "standalone_cva_se": alone_se,
                "incremental_fca": fca_inc,
                "incremental_fca_se": fca_se,
            }
        )
    return rows


def sensitivities(m: CrossCurrencyModel, mkt: desk.Market, credit: Credit, n_paths: int, seed: int):
    """Central bump-and-revalue of CVA with common random numbers, against what independent seeds would give."""
    base = desk.netting_set(mkt)
    w = np.ones(len(base))
    cfgs = [Config("unc", w), Config("csa", w, CSA(threshold=desk.CSA_THRESHOLD))]
    exp_times = desk.grid(mkt)

    def go(model, cr=credit):
        return run(model, base, cfgs, cr, exp_times, n_paths, seed)

    r0 = go(m)
    bumps = [
        ("USD rates +1 bp", "per bp", dict(dom_bp=1.0), dict(dom_bp=-1.0), 1.0),
        ("GBP rates +1 bp", "per bp", dict(frn_bp=1.0), dict(frn_bp=-1.0), 1.0),
        ("GBPUSD +1%", "per 1%", dict(fx_rel=0.01), dict(fx_rel=-0.01), 1.0),
        ("GBPUSD vol +1 pt", "per vol point", dict(fx_vol_abs=0.01), dict(fx_vol_abs=-0.01), 1.0),
    ]
    rows = []
    for label, unit, up, dn, h in bumps:
        ru, rd = go(m.bumped(**up)), go(m.bumped(**dn))
        for key in ("unc", "csa"):
            xu = ru[key]._cat("path_cva")
            xd = rd[key]._cat("path_cva")
            d = (xu - xd) / (2 * h)
            se_crn = d.std(ddof=1) / np.sqrt(d.size)
            se_ind = np.sqrt(xu.var(ddof=1) / xu.size + xd.var(ddof=1) / xd.size) / (2 * h)
            rows.append({"bump": label, "unit": unit, "netting_set": key, "delta": float(d.mean()),
                         "se_crn": float(se_crn), "se_independent": float(se_ind)})
    cr_up = desk.credit(mkt, cpty_bp=desk.CPTY_CDS_BP + 1.0)
    ru = go(m, cr_up)
    for key in ("unc", "csa"):
        d = ru[key]._cat("path_cva") - r0[key]._cat("path_cva")
        rows.append({"bump": "counterparty CDS +1 bp", "unit": "per bp", "netting_set": key, "delta": float(d.mean()),
                     "se_crn": float(d.std(ddof=1) / np.sqrt(d.size)),
                     "se_independent": float(np.sqrt(2) * r0[key]._cat("path_cva").std(ddof=1) / np.sqrt(d.size))})
    return rows, r0


def spread_ladder(m, mkt, n_paths, seed, spreads=(50.0, 100.0, 200.0, 400.0)):
    base = desk.netting_set(mkt)
    w = np.ones(len(base))
    exp_times = desk.grid(mkt)
    rows = []
    for s in spreads:
        r = run(m, base, [Config("unc", w), Config("csa", w, CSA(threshold=desk.CSA_THRESHOLD))],
                desk.credit(mkt, cpty_bp=s), exp_times, n_paths, seed)
        cu, su = r["unc"].cva()
        cc, sc = r["csa"].cva()
        rows.append({"cpty_cds_bp": s, "cva_uncollateralised": cu, "se_unc": su, "cva_csa": cc, "se_csa": sc})
    return rows


# ---- portfolio optimisation: the CVA-minimising restructuring ---------------------------------------
def optimise_restructuring(m: CrossCurrencyModel, mkt: desk.Market, credit: Credit, n_paths: int, seed: int,
                           check_paths: int, check_seed: int):
    """Notionals of two new trades (USD 7y pay-fixed swap, 2y forward selling GBP) that minimise the netting set's
    uncollateralised CVA, found on one set of paths and re-priced on independent paths (no optimisation bias)."""
    from scipy.optimize import minimize

    from .engine import Weights, simulate_cube

    base = desk.netting_set(mkt)
    cands = desk.candidates(mkt)
    hedges = [cands[1], cands[3]]
    trades = base + hedges
    exp_times = desk.grid(mkt)
    w = Weights.build(exp_times, credit)
    cube = simulate_cube(m, trades, exp_times, 0.0, n_paths, np.random.default_rng(seed))
    vb = cube.values[: len(base)].sum(axis=0)
    u = cube.values[len(base):]
    d = cube.disc

    def cva(x):
        v = vb + x[0] * u[0] + x[1] * u[1]
        return w.lgd_c * float(np.mean(w.dpd_c @ (d * np.maximum(v, 0.0))))

    best = minimize(cva, np.zeros(2), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1.0, "maxiter": 400})
    x = best.x
    k = len(trades)
    wb = np.r_[np.ones(len(base)), 0.0, 0.0]
    cfgs = [Config("base", wb), Config("restructured", wb + np.r_[np.zeros(len(base)), x])]
    for j in range(2):  # each hedge alone at its optimal size
        cfgs.append(Config(f"only_{j}", wb + np.eye(k)[len(base) + j] * x[j]))
    r = run(m, trades, cfgs, credit, exp_times, check_paths, check_seed, mpor=0.0)
    c0, s0 = r["base"].cva()
    c1, s1 = r["restructured"].cva()
    dc, ds = diff_se(r["restructured"], r["base"], "cva")
    df, dfs = diff_se(r["restructured"], r["base"], "fca")
    out = {
        "trades": [h.name for h in hedges],
        "notionals": [float(x[0] * hedges[0].notional), float(x[1] * abs(hedges[1].notional_gbp))],
        "in_sample_cva": [cva(np.zeros(2)), float(best.fun)],
        "cva_base": c0, "cva_base_se": s0, "cva_restructured": c1, "cva_restructured_se": s1,
        "change": dc, "change_se": ds, "change_pct": 100 * dc / c0, "fca_change": df, "fca_change_se": dfs,
    }
    for j in range(2):
        cj, sj = diff_se(r[f"only_{j}"], r["base"], "cva")
        out[f"change_only_{j}"], out[f"change_only_{j}_se"] = cj, sj
    return out


# ---- hedging: do the CVA deltas explain the CVA's daily moves? ----------------------------------------
KEY_TENORS = (2.0, 5.0, 10.0)


def _key_bump(curve, key: float, bp: float):
    shifts = [bp if k == key else 0.0 for k in KEY_TENORS]
    return curve.tenor_shifted(KEY_TENORS, shifts)


def hedge_test(mkt: desk.Market, credit: Credit, n_paths: int, seed: int, n_days: int = 252):
    """Revalue the uncollateralised CVA under each of the past year's daily market moves (GBP and USD zero curves
    node by node, GBPUSD) applied to today's market, on the same paths, and compare with the first-order prediction
    from key-rate (2y, 5y, 10y) and FX deltas: the share of the CVA's daily variance a delta hedge removes."""
    from dataclasses import replace

    from . import data
    from .curves import ZeroCurve
    from .hw import HullWhite

    base = desk.netting_set(mkt)
    w = np.ones(len(base))
    exp_times = desk.grid(mkt)
    m0 = mkt.model()

    def cva(model):
        r = run(model, base, [Config("u", w)], credit, exp_times, n_paths, seed, mpor=0.0)["u"]
        return r._cat("path_cva")

    p0 = cva(m0)
    c0 = float(p0.mean())
    deltas = {}
    for ccy in ("USD", "GBP"):
        for key in KEY_TENORS:
            ms = []
            for bp in (1.0, -1.0):
                if ccy == "USD":
                    ms.append(replace(m0, dom=m0.dom.with_curve(_key_bump(mkt.usd, key, bp))))
                else:
                    ms.append(replace(m0, frn=m0.frn.with_curve(_key_bump(mkt.gbp, key, bp))))
            deltas[(ccy, key)] = float((cva(ms[0]).mean() - cva(ms[1]).mean()) / 2.0)
    fx_up, fx_dn = cva(m0.bumped(fx_rel=0.01)), cva(m0.bumped(fx_rel=-0.01))
    d_fx = float((fx_up.mean() - fx_dn.mean()) / 2.0)  # per 1%
    g_fx = float((fx_up.mean() - 2 * c0 + fx_dn.mean()))  # second difference per (1%)^2

    # the past year's daily moves, on days all three sources publish
    gbp = data.load_gbp()
    usd = data.load_usd_par()
    fx = data.load_fx()
    days = gbp.index.intersection(usd.index).intersection(fx.dropna().index)
    days = days[days <= mkt.date][-(n_days + 1):]
    rows = []
    for d0, d1 in zip(days[:-1], days[1:]):
        g0, g1 = data.gbp_curve(gbp, d0), data.gbp_curve(gbp, d1)
        u0, u1 = data.usd_curve(usd, d0), data.usd_curve(usd, d1)
        dg = g1.zero(mkt.gbp.times) - g0.zero(mkt.gbp.times)
        du = u1.zero(mkt.usd.times) - u0.zero(mkt.usd.times)
        r_fx = float(fx.loc[d1] / fx.loc[d0] - 1.0)
        gbp_s = ZeroCurve(mkt.gbp.times, mkt.gbp.zeros + dg)
        usd_s = ZeroCurve(mkt.usd.times, mkt.usd.zeros + du)
        ms = replace(m0, dom=HullWhite(m0.dom.a, m0.dom.sigma, usd_s), frn=HullWhite(m0.frn.a, m0.frn.sigma, gbp_s),
                     fx0=m0.fx0 * (1.0 + r_fx))
        dc = float(cva(ms).mean() - c0)
        kg = np.interp(KEY_TENORS, mkt.gbp.times, dg) * 1e4
        ku = np.interp(KEY_TENORS, mkt.usd.times, du) * 1e4
        pred_rates = sum(deltas[("USD", k)] * x for k, x in zip(KEY_TENORS, ku)) + sum(
            deltas[("GBP", k)] * x for k, x in zip(KEY_TENORS, kg))
        pred_fx = d_fx * r_fx / 0.01
        rows.append({"date": str(d1.date()), "dcva": dc, "pred_rates": float(pred_rates), "pred_fx": float(pred_fx),
                     "pred_fx_gamma": float(0.5 * g_fx * (r_fx / 0.01) ** 2), "fx_return": r_fx})
    dcva = np.array([r["dcva"] for r in rows])
    pr = np.array([r["pred_rates"] for r in rows])
    pf = np.array([r["pred_fx"] for r in rows])
    pg = np.array([r["pred_fx_gamma"] for r in rows])

    def removed(pred):
        return float(1.0 - np.var(dcva - pred) / np.var(dcva))

    return {
        "n_paths": n_paths,
        "days": len(rows),
        "first_day": rows[0]["date"],
        "last_day": rows[-1]["date"],
        "cva": c0,
        "key_rate_deltas": {f"{c} {k:g}y": v for (c, k), v in deltas.items()},
        "fx_delta_per_pct": d_fx,
        "fx_gamma_per_pct2": g_fx,
        "std_dcva": float(np.std(dcva, ddof=1)),
        "std_hedged": float(np.std(dcva - pr - pf, ddof=1)),
        "variance_removed": removed(pr + pf),
        "variance_removed_fx_only": removed(pf),
        "variance_removed_rates_only": removed(pr),
        "variance_removed_with_fx_gamma": removed(pr + pf + pg),
        "max_abs_dcva": float(np.max(np.abs(dcva))),
        "max_abs_hedged": float(np.max(np.abs(dcva - pr - pf))),
        "rows": rows,
    }


# ---- transaction pricing: a new trade's XVA against the netting set ------------------------------------
def price_trade(m: CrossCurrencyModel, mkt: desk.Market, credit: Credit, trade, n_paths: int, seed: int):
    """Standalone CVA and incremental CVA, DVA, FCA and FBA of a new trade, uncollateralised and under the
    variation-margin agreement, on common random numbers. On the headline's seed and path count, a trade paying on
    the netting set's dates sees the headline's paths, so its numbers match the headline tables."""
    from .engine import MPOR_10BD

    base = desk.netting_set(mkt)
    pays = np.unique(np.concatenate([t.event_times for t in base + desk.candidates(mkt) + [trade]]))
    exp_times = exposure_dates(float(pays.max()), 12, pays, MPOR_10BD)
    wb = np.r_[np.ones(len(base)), 0.0]
    e = np.r_[np.zeros(len(base)), 1.0]
    terms = {"uncollateralised": None, "VM, USD 10m threshold": CSA(threshold=desk.CSA_THRESHOLD)}
    cfgs = []
    for i, csa in enumerate(terms.values()):
        cfgs += [Config(f"base{i}", wb, csa), Config(f"with{i}", wb + e, csa), Config(f"alone{i}", e, csa)]
    res = run(m, base + [trade], cfgs, credit, exp_times, n_paths, seed)
    rows = []
    for i, label in enumerate(terms):
        row = {"terms": label}
        row["standalone_cva"], row["standalone_cva_se"] = res[f"alone{i}"].cva()
        for x in ("cva", "dva", "fca", "fba"):
            row[f"incremental_{x}"], row[f"incremental_{x}_se"] = diff_se(res[f"with{i}"], res[f"base{i}"], x)
        rows.append(row)
    return rows
