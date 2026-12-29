# xva-desk

A cross-asset XVA engine in Python for a GBP/USD netting set: a two-currency Hull-White and lognormal-FX Monte Carlo with exact transitions, collateralised exposure, CVA, DVA, and FVA with Monte Carlo errors, incremental pricing of new trades, and CVA hedges, all checked against closed forms, on free Bank of England and US Treasury data for 17 December 2026.

The question: what does a UK corporate's book of GBP and USD swaps, an FX forward, and a cross-currency swap cost a bank in counterparty and funding risk, what should a new trade be charged, how is the charge hedged, and can the Monte Carlo be trusted?

## Results

- **CVA is $324k uncollateralised, $207k under a $10m-threshold margin agreement, and $41k at zero threshold.** Standard errors are below 0.6% of each XVA on 50,000 paths. Uncollateralised, DVA is $174k, FCA $158k, and FBA $163k; the funding spread equals the bank's CDS spread here, so FBA and DVA overlap and are not added. Peak PFE (97.5%) is $46.1m, the day before the cross-currency swap's five-year exchange of notionals.
- **The Monte Carlo matches every closed form within its error.** The discounted EPE and ENE of the GBP 10y and USD 5y swaps at 13 reset dates match Jamshidian's swaption prices (26 comparisons, largest |z| 2.60, largest EPE error 1.1%), and the 1y FX forward's at 11 dates match Black with stochastic rates (22 comparisons, largest |z| 1.91). Zero-coupon bonds reprice to both input curves at 120 monthly dates (largest |z| 2.06); with the quanto drift switched off, 15 of the 120 GBP dates fall beyond 3 standard errors. On an annual grid the GBP swap's CVA is $207.7k ± 0.9k, against $208.1k from the swaption strip.
- **A new trade's charge depends on the book.** A USD 7y swap costs $91.5k of CVA standalone receiving fixed and $103.6k paying fixed, but $41.2k and −$11.3k added to the netting set. Paying fixed earns a rebate because it loses when rates fall, which is when the book, long GBP duration, is most in the money (USD and GBP rates move with a 0.64 weekly correlation). Netting cuts the sum of the four trades' standalone CVAs, $498.5k, by 35%. Sized by optimisation and re-priced on independent paths, a $75m pay-fixed USD 7y swap with a £50m 2y forward selling GBP cuts the netting set's CVA by 5.0%.
- **The CVA is hedged by its deltas.** Uncollateralised CVA rises $20.6k per 1% rise in GBPUSD, $12.5k per vol point, $1.9k per bp of USD rates, and $3.0k per bp of counterparty spread, and falls $3.7k per bp of GBP rates. Common random numbers cut the standard error of the USD rate delta to $6, against $1,294 with independent seeds. Replaying the past year's 252 daily moves of both curves and GBPUSD on today's book, a hedge of the key-rate and FX deltas removes 99.8% of the variance of the CVA's daily changes (standard deviation $18,355 before, $899 after).

| netting set (USD thousands, ±1 SE) | CVA | DVA | FCA | FBA | peak PFE 97.5%, USD m |
|---|---|---|---|---|---|
| uncollateralised | 324.0 ± 1.8 | 174.2 ± 0.7 | 157.7 ± 0.9 | 163.3 ± 0.7 | 46.1 |
| variation margin, USD 10m threshold, 10-day MPoR | 207.1 ± 0.9 | 128.5 ± 0.4 | 100.7 ± 0.4 | 120.2 ± 0.4 | 15.8 |
| variation margin, zero threshold, 10-day MPoR | 41.44 ± 0.04 | 21.47 ± 0.02 | 20.25 ± 0.02 | 20.39 ± 0.02 | 23.6 |

The zero-threshold peak is the settlement spike after the five-year exchange: under the classical margin model the bank pays during the margin period while collateral it posted is still with the counterparty.

![exposure](results/figures/exposure.png)
![validation](results/figures/validation.png)
![pricing and hedging](results/figures/pricing_hedging.png)

All numbers are in `results/run.json` and `results/summary.md`; the detail is in [docs/method.md](docs/method.md).

## How it works

- **Curves.** The Bank of England's SONIA OIS spot curve (continuously compounded, 1 month to 25 years) and a zero curve bootstrapped from the Treasury par curve, which stands in for SOFR OIS. GBPUSD is the Bank's 4 pm spot. `scripts/download.py` records each file's URL, retrieval time, and SHA-256.
- **Model.** Hull-White one-factor in each currency, fitted exactly to its curve, and lognormal GBPUSD with the rate differential as drift and the quanto drift on the GBP rate. The state (each short rate, its time integral, and the FX Brownian motion) is Gaussian, so every step is drawn exactly from its conditional distribution, with no discretisation error.
- **Calibration.** Swaption and FX option vols are not free, so Hull-White is fitted to the past year's realised vol of 2- to 10-year zero rates (GBP a = 0.084, sigma = 115 bp; USD a = 0.025, sigma = 85 bp), GBPUSD vol is the realised 6.2%, and correlations come from two years of weekly moves.
- **Netting set.** The bank receives fixed on a GBP 10y swap (£100m), pays fixed on a USD 5y swap ($150m), sells £50m one year forward, and receives GBP against USD on a 5y fixed-fixed cross-currency swap (£75m), all struck at market. Mid-period swap values use the simulated compounding of the overnight rate.
- **Exposure and collateral.** EE, ENE, and PFE on month-end dates to 10 years. Two-way variation margin with a threshold and a 10-business-day margin period of risk, with extra dates inside each settlement spike so it carries its true width.
- **XVA.** Hazard rates bootstrapped from CDS spreads (inputs: 100 bp for the counterparty, 50 bp for the bank, and 40% recovery), CVA and DVA, FCA and FBA on a 50 bp funding spread, Euler allocation by trade, incremental XVA, bump-and-revalue sensitivities on common random numbers, a Nelder-Mead restructuring, and a replay of historical daily moves for the hedge.
- **Pricing tool.** `python -m xva price` quotes a new swap or GBPUSD forward at market: its standalone CVA and its incremental CVA, DVA, FCA, and FBA against the netting set, uncollateralised and under the margin agreement. On the headline's seed it reproduces the numbers above (the USD 7y receiver: $91.5k standalone, $41.2k incremental).

## Tests

26 tests (about a minute) check the maths against closed forms:

- **Curves and Hull-White.** The Treasury bootstrap reprices the par bonds to 1e-12; the variance V(t,T) matches numerical integration to 1e-10; Jamshidian's swaption prices match adaptive quadrature under the expiry-forward measure to 1e-9, with payer-receiver parity.
- **Simulation.** The step covariances match their closed forms; bonds reprice in both currencies, including a GBP bond held in USD (the quanto drift); every trade is worth zero at inception, and E[D(0,t) V(t)] equals today's value of the remaining flows at mid-period dates.
- **Credit and exposure.** The CDS bootstrap reprices every quote; for a Brownian portfolio value with zero threshold the collateralised EE equals s sqrt(d / 2 pi); collateral received never adds exposure; Euler allocations add up; swap and FX-forward exposures match Jamshidian and Black within four standard errors.
- **Data and pricing.** The valuation date, row counts, and hashes match the provenance file, the Bank's spot curve integrates its own forward curve only when read as continuously compounded, and the Hull-White fit is interior and within 10% of the realised vol at every tenor in both currencies; the pricer charges nothing for a zero trade.

## Limitations

- Implied data are not free. Vols are realised: Hull-White is fitted to realised zero-rate vols rather than swaptions, and GBPUSD uses its realised 6.2%. Implied vols usually sit above realised ones (the premium measured in [vol-dynamics](https://github.com/m-ichaels/vol-dynamics)), so the FX-driven exposure is probably understated; the vega is $12.5k per vol point.
- The USD curve is the Treasury curve, not SOFR OIS, and there is no cross-currency basis.
- CDS spreads are inputs. CVA rises less than in proportion to the counterparty's spread, because a riskier counterparty is less likely to survive to the later exposures: $167k, $324k, $608k, and $1,074k at 50, 100, 200, and 400 bp.
- Exposure and default are independent (no wrong-way risk), CVA and DVA are unilateral with risk-free close-out, and FBA overlaps DVA.
- One factor per currency misses curve twists and the hump in the vol term structure: the 1-year point, anchored by policy rates, is left out of the fit.
- Conventions are simplified: annual periods without day counts or holidays, no minimum transfer amount or initial margin, and no KVA or MVA.
- The hedge test holds credit spreads and vols fixed and replays moves on today's book, so it measures first-order hedge accuracy, not hedging costs.

## How to run

```
pip install -e .[test]
python -m pytest -q          # 26 tests, about a minute
python -m xva run            # about 4 minutes on an unshared core: results/run.json, summary.md, figures
python -m xva figures        # redraw the figures and summary from results/run.json
python -m xva price --trade swap --ccy USD --years 7 --notional 100e6 --side receive   # XVA of a new trade
python scripts/download.py   # refresh data/ from the sources (the committed data reproduce the results)
```

CI runs the tests and the whole study on the committed data with small path counts (`python -m xva run --quick`).
