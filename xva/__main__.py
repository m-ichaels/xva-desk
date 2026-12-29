"""Run the whole study: python -m xva run [--paths N] [--quick]."""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def _pin():
    try:
        import psutil

        psutil.Process().cpu_affinity([2])
    except Exception:
        pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m xva")
    ap.add_argument("command", choices=["run", "figures"], help="run: the whole study; figures: redraw from run.json")
    ap.add_argument("--paths", type=int, default=50_000, help="paths for the headline and sensitivities")
    ap.add_argument("--validation-paths", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--quick", action="store_true", help="small path counts, for CI")
    ap.add_argument("--out", type=Path, default=RESULTS)
    args = ap.parse_args(argv)
    _pin()
    if args.quick:
        args.paths, args.validation_paths = 4_000, 8_000

    from . import analysis, desk, report

    if args.command == "figures":
        out = json.loads((args.out / "run.json").read_text(encoding="utf-8"))
        report.figures(out, args.out / "figures")
        (args.out / "summary.md").write_text(report.summary_md(out), encoding="utf-8")
        return 0

    t0 = time.time()
    mkt = desk.load_market()
    m = mkt.model()
    cr = desk.credit(mkt)
    out: dict = {"n_paths": args.paths, "validation_paths": args.validation_paths, "seed": args.seed}
    out["market"] = report.market_json(mkt, cr)

    print("validation ...", flush=True)
    out["validation"] = {
        "bonds": analysis.validate_bonds(m, args.validation_paths // 2, args.seed + 1),
        **analysis.validate_exposures(m, mkt, cr, args.validation_paths, args.seed + 2),
    }
    # the same check with the quanto drift switched off: does the validation notice?
    nq = [r for r in analysis.validate_bonds(replace(m, quanto=False), args.validation_paths // 2, args.seed + 1)
          if r["ccy"] == "GBP"]
    out["validation"]["bonds_without_quanto"] = {
        "dates": len(nq), "max_abs_z": max(abs(r["z"]) for r in nq), "beyond_3se": sum(abs(r["z"]) > 3 for r in nq)}
    base = desk.netting_set(mkt)
    ns = [n for n in (2_500, 5_000, 10_000, 20_000, 40_000, 80_000) if n <= max(args.paths * 2, 5_000)]
    out["validation"]["convergence"] = analysis.convergence(m, base, cr, desk.grid(mkt), ns, args.seed)

    print("headline ...", flush=True)
    trades, base, cands, exp_times, res = analysis.headline(m, mkt, cr, args.paths, args.seed)
    out["headline"] = report.headline_json(trades, base, cands, exp_times, res)
    out["incremental"] = analysis.incremental(res, cands)

    print("sensitivities ...", flush=True)
    # the same seed and grid as the headline, so the base CVA is the same number in every table
    sens, _ = analysis.sensitivities(m, mkt, cr, args.paths, args.seed)
    out["sensitivities"] = sens
    out["hedges"] = report.hedge_equivalents(mkt, sens)
    out["spread_ladder"] = analysis.spread_ladder(m, mkt, args.paths, args.seed)

    print("restructuring and hedge test ...", flush=True)
    out["restructuring"] = analysis.optimise_restructuring(
        m, mkt, cr, min(args.paths, 20_000), args.seed + 5, args.paths, args.seed + 6)
    out["hedge_test"] = analysis.hedge_test(mkt, cr, 1_000 if args.quick else 2_500, args.seed + 7)
    out["runtime_s"] = round(time.time() - t0, 1)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "run.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    report.figures(out, args.out / "figures")
    (args.out / "summary.md").write_text(report.summary_md(out), encoding="utf-8")
    print(f"done in {out['runtime_s']} s -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
