"""results/run.json, results/summary.md and the figures."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import calibrate
from .curves import ZeroCurve

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


# ---- json -----------------------------------------------------------------------------------------
def _fit_json(f: calibrate.HWFit):
    return {
        "a": f.a,
        "sigma_bp": f.sigma * 1e4,
        "tenors": f.tenors.tolist(),
        "realised_vol_bp": f.realised_bp.tolist(),
        "model_vol_bp": f.model_bp.tolist(),
        "daily_changes": f.n_obs,
        "a_at_bound": bool(f.at_bound),
    }


def market_json(mkt, credit):
    tenors = [1.0, 2.0, 5.0, 10.0]
    return {
        "date": str(mkt.date.date()),
        "gbpusd": mkt.fx0,
        "gbp_zero_pct": {f"{t:g}y": float(mkt.gbp.zero(t) * 100) for t in tenors},
        "usd_zero_pct": {f"{t:g}y": float(mkt.usd.zero(t) * 100) for t in tenors},
        "hull_white_gbp": _fit_json(mkt.hw_gbp),
        "hull_white_usd": _fit_json(mkt.hw_usd),
        "realised_vol_1y_2y_bp": mkt.vol_1y_2y_bp,
        "hull_white_fit_with_1y": mkt.fit_with_1y,
        "fx_vol": mkt.fx_vol,
        "fx_vol_daily_returns": mkt.fx_vol_obs,
        "corr_order": ["USD rate", "GBP rate", "GBPUSD"],
        "corr": mkt.corr.tolist(),
        "corr_weekly_changes": mkt.corr_obs,
        "cpty_hazard": credit.cpty.hazards.tolist(),
        "own_hazard": credit.own.hazards.tolist(),
        "recovery": credit.recovery_cpty,
        "funding_spread_bp": credit.funding_spread * 1e4,
    }


def _trade_json(t):
    d = {"name": t.name, "type": type(t).__name__}
    for k in ("ccy", "notional", "fixed_rate", "maturity", "notional_gbp", "notional_usd", "strike", "rate_gbp",
              "rate_usd"):
        if hasattr(t, k):
            v = getattr(t, k)
            d[k] = float(v) if not isinstance(v, str) else v
    return d


def headline_json(trades, base, cands, exp_times, res):
    out = {"trades": [_trade_json(t) for t in base], "candidates": [_trade_json(t) for t in cands], "sets": {}}
    for key in ("uncollateralised", "csa_threshold", "csa_zero_threshold"):
        r = res[key]
        ee, ee_se = r.ee()
        pfe, lo, hi = r.pfe()
        i, j = int(np.argmax(ee)), int(np.argmax(pfe))
        row = {}
        for x in ("cva", "dva", "fca", "fba"):
            v, se = getattr(r, x)()
            row[x], row[x + "_se"] = v, se
        row.update(
            peak_ee=float(ee[i]), peak_ee_se=float(ee_se[i]), peak_ee_t=float(exp_times[i]),
            peak_pfe=float(pfe[j]), peak_pfe_ci=[float(lo[j]), float(hi[j])], peak_pfe_t=float(exp_times[j]),
            ee_le_uncollateralised=bool(np.all(ee <= res["uncollateralised"].ee()[0] + 1e-9)),
            profile={"t": exp_times.tolist(), "ee": ee.tolist(), "ee_se": ee_se.tolist(), "ene": r.ene().tolist(),
                     "pfe": pfe.tolist(), "pfe_lo": lo.tolist(), "pfe_hi": hi.tolist()},
        )
        out["sets"][key] = row
    alloc, alloc_se = res["uncollateralised"].allocation()
    alone = [res[f"alone_{j}"].cva() for j in range(len(base))]
    out["allocation"] = [
        {"trade": t.name, "euler_cva": float(alloc[j]), "euler_se": float(alloc_se[j]),
         "standalone_cva": alone[j][0], "standalone_se": alone[j][1]}
        for j, t in enumerate(base)
    ]
    tot = res["uncollateralised"].cva()[0]
    s_alone = sum(a[0] for a in alone)
    out["netting"] = {"sum_standalone_cva": s_alone, "netted_cva": tot, "benefit_pct": 100 * (1 - tot / s_alone),
                      "sum_euler": float(alloc.sum())}
    return out


def hedge_equivalents(mkt, sens):
    """Translate the uncollateralised CVA deltas into hedge trades: spot GBP and par swaps."""

    def payer_dv01(curve: ZeroCurve, T):
        k = curve.par_swap_rate(T)
        pay = np.arange(1, T + 1.0)

        def v(c):
            return 1 - c.df(float(T)) - k * c.df(pay).sum()

        return (v(curve.shifted(1.0)) - v(curve.shifted(-1.0))) / 2.0

    d = {r["bump"]: r["delta"] for r in sens if r["netting_set"] == "unc"}
    fx = d["GBPUSD +1%"] / (0.01 * mkt.fx0)
    usd = d["USD rates +1 bp"] / payer_dv01(mkt.usd, 5)
    gbp = d["GBP rates +1 bp"] / (payer_dv01(mkt.gbp, 10) * mkt.fx0)
    return {
        "spot_gbp_to_buy": float(fx),
        "usd_5y_payer_notional": float(usd),
        "gbp_10y_payer_notional": float(gbp),
        "note": "positive = buy GBP / pay fixed; each hedge offsets the CVA's first-order move",
    }


# ---- figures --------------------------------------------------------------------------------------
def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def figures(out, fig_dir: Path):
    """All figures from run.json alone."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK, "axes.titlesize": 10})

    # exposure profiles
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, key, title in (
        (axes[0], "uncollateralised", "Uncollateralised"),
        (axes[1], "csa_threshold", "Two-way VM, USD 10m threshold, 10-day MPoR"),
    ):
        pr = out["headline"]["sets"][key]["profile"]
        t = np.array(pr["t"])
        ax.plot(t, np.array(pr["pfe"]) / 1e6, color=ORANGE, lw=2, label="PFE 97.5%")
        ax.plot(t, np.array(pr["ee"]) / 1e6, color=BLUE, lw=2, label="EE")
        ax.plot(t, np.array(pr["ene"]) / 1e6, color=AQUA, lw=2, label="ENE")
        if key == "csa_threshold":
            p0 = out["headline"]["sets"]["csa_zero_threshold"]["profile"]
            ax.plot(t, np.array(p0["ee"]) / 1e6, color=BLUE, lw=1.2, ls="--", label="EE, zero threshold")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(title, loc="left")
        ax.set_xlabel("years")
        _style(ax)
    axes[0].set_ylabel("USD m")
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(fig_dir / "exposure.png", dpi=150)
    plt.close(fig)

    # validation against closed forms, and convergence
    v = out["validation"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.7))
    ax = axes[0]
    for name, col in (("GBP 10y swap, receive fixed", BLUE), ("USD 5y swap, pay fixed", ORANGE)):
        rows = [r for r in v["swaps"] if r["trade"] == name]
        t = np.array([r["t"] for r in rows])
        short = name.split(",")[0]
        ax.plot(t, [r["epe_jamshidian"] / 1e6 for r in rows], color=col, lw=2, label=f"{short}: Jamshidian")
        ax.errorbar(t, [r["epe_mc"] / 1e6 for r in rows], yerr=[2 * r["epe_se"] / 1e6 for r in rows], fmt="o",
                    ms=4, color=col, mfc="white", mew=1.5, capsize=2, lw=1, label=f"{short}: Monte Carlo ±2 SE")
    ax.set_title("Swap EPE at reset dates", loc="left")
    ax.set_xlabel("years")
    ax.set_ylabel("USD m (discounted)")
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    _style(ax)
    ax = axes[1]
    rows = v["fx_forward"]
    t = np.array([r["t"] for r in rows])
    for key, lab, col in (("epe", "EPE", BLUE), ("ene", "ENE", ORANGE)):
        ax.plot(t, [r[f"{key}_black"] / 1e6 for r in rows], color=col, lw=2, label=f"{lab}: Black, stochastic rates")
        ax.errorbar(t, [r[f"{key}_mc"] / 1e6 for r in rows], yerr=[2 * r[f"{key}_se"] / 1e6 for r in rows],
                    fmt="o", ms=4, color=col, mfc="white", mew=1.5, capsize=2, lw=1, label=f"{lab}: Monte Carlo ±2 SE")
    ax.set_title("1y GBPUSD forward, GBP 50m, at the money (EPE = ENE)", loc="left")
    ax.set_xlabel("years")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    _style(ax)
    ax = axes[2]
    conv = v["convergence"]
    n = np.array([r["n_paths"] for r in conv])
    c = np.array([r["cva"] for r in conv]) / 1e3
    se = np.array([r["se"] for r in conv]) / 1e3
    ax.errorbar(n, c, yerr=2 * se, fmt="o", ms=5, color=BLUE, mfc="white", mew=1.5, capsize=3, lw=1.2,
                label="independent seeds, ±2 SE")
    ax.axhline(out["headline"]["sets"]["uncollateralised"]["cva"] / 1e3, color=INK2, lw=1, ls="--",
               label=f"headline ({out['n_paths']:,} paths)")
    ax.set_xscale("log")
    ax.set_xticks(n, [f"{k / 1e3:g}k" for k in n])
    ax.minorticks_off()
    ax.set_xlabel("paths")
    ax.set_ylabel("USD thousands")
    ax.set_title("Convergence of the uncollateralised CVA", loc="left")
    ax.legend(frameon=False, fontsize=7)
    _style(ax)
    fig.tight_layout()
    fig.savefig(fig_dir / "validation.png", dpi=150)
    plt.close(fig)

    # transaction pricing and hedging
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    inc = out["incremental"]
    y = np.arange(len(inc))
    ax.barh(y - 0.2, [r["standalone_cva"] / 1e3 for r in inc], height=0.38, color=BLUE, label="standalone",
            xerr=[2 * r["standalone_cva_se"] / 1e3 for r in inc], error_kw={"lw": 1, "ecolor": INK2})
    ax.barh(y + 0.2, [r["incremental_cva"] / 1e3 for r in inc], height=0.38, color=ORANGE,
            label="incremental to the netting set", xerr=[2 * r["incremental_cva_se"] / 1e3 for r in inc],
            error_kw={"lw": 1, "ecolor": INK2})
    ax.set_yticks(y, [r["trade"] for r in inc], fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("CVA, USD thousands (±2 SE)")
    ax.set_title("CVA charge for a new trade", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _style(ax)
    ax = axes[1]
    ht = out["hedge_test"]
    dc = np.array([r["dcva"] for r in ht["rows"]]) / 1e3
    pr = np.array([r["pred_rates"] + r["pred_fx"] for r in ht["rows"]]) / 1e3
    lim = 1.05 * max(np.abs(dc).max(), np.abs(pr).max())
    ax.plot([-lim, lim], [-lim, lim], color=INK2, lw=1, ls="--")
    ax.scatter(pr, dc, s=14, color=BLUE, alpha=0.8, edgecolors="white", linewidths=0.5)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("key-rate and FX deltas x the day's move, USD thousands")
    ax.set_ylabel("CVA change, USD thousands")
    ax.set_title(f"{ht['days']} daily moves replayed on today's book", loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(fig_dir / "pricing_hedging.png", dpi=150)
    plt.close(fig)


# ---- summary --------------------------------------------------------------------------------------
def _k(x):
    return f"{x / 1e3:,.1f}"


def _pm(v, se):
    """Value ± standard error in USD thousands, with a second decimal when the error is below 50 dollars."""
    if se < 50:
        return f"{v / 1e3:,.2f} ± {se / 1e3:.2f}"
    return f"{v / 1e3:,.1f} ± {se / 1e3:.1f}"


def _usd(x):
    return f"{x:,.0f}"


def _m(x):
    return f"{x / 1e6:,.2f}"


def summary_md(out) -> str:
    mk, h, v = out["market"], out["headline"], out["validation"]
    L = [f"# Results ({mk['date']}, {out['n_paths']:,} paths; validation {out['validation_paths']:,})", ""]
    L += ["## Market and model", ""]
    L += [f"- GBPUSD {mk['gbpusd']:.4f}; realised GBPUSD vol {100 * mk['fx_vol']:.2f}% "
          f"({mk['fx_vol_daily_returns']} daily returns)."]
    for c in ("gbp", "usd"):
        f = mk[f"hull_white_{c}"]
        L.append(f"- Hull-White {c.upper()}: a = {f['a']:.4f}, sigma = {f['sigma_bp']:.1f} bp; "
                 f"realised vs model zero-rate vol (bp a year) at {', '.join(f'{t:g}y' for t in f['tenors'])}: "
                 + ", ".join(f"{a:.0f}/{b:.0f}" for a, b in zip(f["realised_vol_bp"], f["model_vol_bp"])) + ".")
    v12 = mk["realised_vol_1y_2y_bp"]
    w1 = mk["hull_white_fit_with_1y"]
    L.append(f"- Realised zero-rate vol at 1y and 2y (bp a year, left out of / in the fit): "
             f"GBP {v12['GBP'][0]:.0f} and {v12['GBP'][1]:.0f}, USD {v12['USD'][0]:.0f} and {v12['USD'][1]:.0f}. "
             f"With the 1y point in the fit, a = {w1['GBP']['a']:.4f} (GBP) and {w1['USD']['a']:.4f} (USD"
             + (", at its lower bound)." if w1["USD"]["a_at_lower_bound"] else ")."))
    c = np.array(mk["corr"])
    L.append(f"- Weekly correlations ({mk['corr_weekly_changes']} weeks): USD-GBP rates {c[0, 1]:.2f}, "
             f"USD rates-GBPUSD {c[0, 2]:.2f}, GBP rates-GBPUSD {c[1, 2]:.2f}.")
    L.append(f"- Hazard rates: counterparty {100 * mk['cpty_hazard'][2]:.3f}%, own {100 * mk['own_hazard'][2]:.3f}% "
             f"(flat CDS inputs, recovery {mk['recovery']:.0%}); funding spread {mk['funding_spread_bp']:.0f} bp.")
    L += ["", "## XVA of the netting set (USD thousands, ±1 SE)", "",
          "| | CVA | DVA | FCA | FBA | peak EE (USD m) | peak PFE 97.5% (USD m) |", "|---|---|---|---|---|---|---|"]
    for key, lab in (("uncollateralised", "uncollateralised"), ("csa_threshold", "VM, USD 10m threshold"),
                     ("csa_zero_threshold", "VM, zero threshold")):
        r = h["sets"][key]
        L.append(f"| {lab} | {_pm(r['cva'], r['cva_se'])} | {_pm(r['dva'], r['dva_se'])} | "
                 f"{_pm(r['fca'], r['fca_se'])} | {_pm(r['fba'], r['fba_se'])} | "
                 f"{_m(r['peak_ee'])} ({r['peak_ee_t']:.2f}y) | {_m(r['peak_pfe'])} ({r['peak_pfe_t']:.2f}y) |")
    L += ["", "## CVA by trade (uncollateralised, USD thousands)", "", "| trade | Euler allocation | standalone |",
          "|---|---|---|"]
    for r in h["allocation"]:
        L.append(f"| {r['trade']} | {_k(r['euler_cva'])} ± {_k(r['euler_se'])} | "
                 f"{_k(r['standalone_cva'])} ± {_k(r['standalone_se'])} |")
    n = h["netting"]
    L.append(f"| **total** | **{_k(n['sum_euler'])}** | {_k(n['sum_standalone_cva'])} (netting saves "
             f"{n['benefit_pct']:.0f}%) |")
    L += ["", "## Incremental CVA of a new trade (USD thousands)", "",
          "| trade | standalone | incremental | incremental FCA |", "|---|---|---|---|"]
    for r in out["incremental"]:
        L.append(f"| {r['trade']} | {_k(r['standalone_cva'])} ± {_k(r['standalone_cva_se'])} | "
                 f"{_k(r['incremental_cva'])} ± {_k(r['incremental_cva_se'])} | "
                 f"{_k(r['incremental_fca'])} ± {_k(r['incremental_fca_se'])} |")
    L += ["", "## CVA sensitivities (central bump and revalue, USD)", "",
          "| bump | netting set | ΔCVA | SE, common random numbers | SE, independent seeds |", "|---|---|---|---|---|"]
    for r in out["sensitivities"]:
        L.append(f"| {r['bump']} | {'uncollateralised' if r['netting_set'] == 'unc' else 'VM, USD 10m threshold'} | "
                 f"{r['delta']:,.0f} | {r['se_crn']:,.0f} | {r['se_independent']:,.0f} |")
    hg = out["hedges"]
    fx_side = "buy" if hg["spot_gbp_to_buy"] > 0 else "sell"
    u_side = "pay" if hg["usd_5y_payer_notional"] > 0 else "receive"
    g_side = "pay" if hg["gbp_10y_payer_notional"] > 0 else "receive"
    L.append("")
    L.append(f"Hedge equivalents of the uncollateralised deltas: "
             f"{fx_side} GBP {abs(hg['spot_gbp_to_buy']) / 1e6:,.2f}m spot; "
             f"{u_side} fixed on USD {abs(hg['usd_5y_payer_notional']) / 1e6:,.1f}m of 5y swap; "
             f"{g_side} fixed on GBP {abs(hg['gbp_10y_payer_notional']) / 1e6:,.1f}m of 10y swap.")
    L += ["", "## CVA against the counterparty's CDS spread (USD thousands)", "",
          "| CDS (bp) | uncollateralised | VM, USD 10m threshold |", "|---|---|---|"]
    for r in out["spread_ladder"]:
        L.append(f"| {r['cpty_cds_bp']:.0f} | {_k(r['cva_uncollateralised'])} ± {_k(r['se_unc'])} | "
                 f"{_k(r['cva_csa'])} ± {_k(r['se_csa'])} |")
    rs = out["restructuring"]
    L += ["", "## CVA-minimising restructuring (uncollateralised)", "",
          f"Adding {rs['trades'][0]} on USD {rs['notionals'][0] / 1e6:,.0f}m and {rs['trades'][1]} on GBP "
          f"{rs['notionals'][1] / 1e6:,.0f}m (sizes chosen on {min(out['n_paths'], 20_000):,} paths, re-priced on "
          f"{out['n_paths']:,} independent ones) moves CVA from {_k(rs['cva_base'])} to {_k(rs['cva_restructured'])} "
          f"(change {_k(rs['change'])} ± {_k(rs['change_se'])}, {rs['change_pct']:.1f}%); FCA changes "
          f"{_k(rs['fca_change'])} ± {_k(rs['fca_change_se'])}. Alone, the swap changes CVA by "
          f"{_k(rs['change_only_0'])} ± {_k(rs['change_only_0_se'])} and the forward by "
          f"{_k(rs['change_only_1'])} ± {_k(rs['change_only_1_se'])}."]
    ht = out["hedge_test"]
    L += ["", "## Hedge test: the past year's daily moves replayed on today's book", "",
          f"{ht['days']} days ({ht['first_day']} to {ht['last_day']}), {ht['n_paths']:,} paths with common random "
          f"numbers. Daily CVA change (USD): s.d. {_usd(ht['std_dcva'])}, largest {_usd(ht['max_abs_dcva'])}. After a "
          f"hedge of the key-rate (2y, 5y, 10y) and FX deltas: s.d. {_usd(ht['std_hedged'])}, largest "
          f"{_usd(ht['max_abs_hedged'])}. Variance removed: {100 * ht['variance_removed']:.1f}% (rates only "
          f"{100 * ht['variance_removed_rates_only']:.1f}%, FX only {100 * ht['variance_removed_fx_only']:.1f}%; "
          f"adding FX gamma {100 * ht['variance_removed_with_fx_gamma']:.1f}%).", "",
          "| key-rate delta (USD per bp) | value |", "|---|---|"]
    for k_, v_ in ht["key_rate_deltas"].items():
        L.append(f"| {k_} | {v_:,.0f} |")
    L.append(f"| GBPUSD (USD per 1%) | {ht['fx_delta_per_pct']:,.0f} |")
    L += ["", "## Validation", ""]
    b = v["bonds"]
    for ccy, what in (("USD", "E[D(0,t)] vs P_USD(0,t)"), ("GBP", "E[D(0,t) X(t)]/X(0) vs P_GBP(0,t)")):
        rows = [r for r in b if r["ccy"] == ccy]
        L.append(f"- Bonds, {what}: {len(rows)} monthly dates, max |z| {max(abs(r['z']) for r in rows):.2f}, "
                 f"max |price error| {1e4 * max(abs(r['mc'] / r['curve'] - 1) for r in rows):.1f} bp of price.")
    if "bonds_without_quanto" in v:
        nq = v["bonds_without_quanto"]
        L.append(f"- The same GBP check with the quanto drift switched off: max |z| {nq['max_abs_z']:.2f}, "
                 f"{nq['beyond_3se']} of {nq['dates']} dates beyond 3 SE.")
    sw = v["swaps"]
    zs = [abs(r["epe_z"]) for r in sw] + [abs(r["ene_z"]) for r in sw]
    L.append(f"- Swap EPE and ENE vs Jamshidian: {len(zs)} comparisons, max |z| {max(zs):.2f}, "
             f"{sum(z < 2 for z in zs)} within 2 SE; max relative error "
             f"{100 * max(abs(r['epe_mc'] / r['epe_jamshidian'] - 1) for r in sw):.2f}% (EPE).")
    fx = v["fx_forward"]
    zf = [abs(r["epe_z"]) for r in fx] + [abs(r["ene_z"]) for r in fx]
    L.append(f"- FX forward EPE and ENE vs Black: {len(zf)} comparisons, max |z| {max(zf):.2f}, "
             f"{sum(z < 2 for z in zf)} within 2 SE.")
    sc = v["swap_cva"]
    L.append(f"- Single-swap CVA ({sc['trade']}, annual grid): "
             f"Monte Carlo {_k(sc['mc'])} ± {_k(sc['se'])} vs swaption strip {_k(sc['strip'])} (z = {sc['z']:.2f}).")
    L.append("- Convergence (uncollateralised CVA, independent seeds): "
             + "; ".join(f"{r['n_paths']:,}: {_k(r['cva'])} ± {_k(r['se'])}" for r in v["convergence"]) + ".")
    L += ["", f"Runtime {out['runtime_s']:.0f} s on one core.", ""]
    return "\n".join(L)
