# Results (2026-12-17, 50,000 paths; validation 100,000)

## Market and model

- GBPUSD 1.2749; realised GBPUSD vol 6.23% (252 daily returns).
- Hull-White GBP: a = 0.0843, sigma = 115.4 bp; realised vs model zero-rate vol (bp a year) at 2y, 3y, 5y, 7y, 10y: 106/106, 105/102, 92/94, 85/87, 80/78.
- Hull-White USD: a = 0.0246, sigma = 84.6 bp; realised vs model zero-rate vol (bp a year) at 2y, 3y, 5y, 7y, 10y: 81/83, 82/82, 81/80, 79/78, 74/75.
- Realised zero-rate vol at 1y and 2y (bp a year, left out of / in the fit): GBP 84 and 106, USD 60 and 80. With the 1y point in the fit, a = 0.0354 (GBP) and 0.0010 (USD, at its lower bound).
- Weekly correlations (105 weeks): USD-GBP rates 0.64, USD rates-GBPUSD -0.38, GBP rates-GBPUSD -0.13.
- Hazard rates: counterparty 1.657%, own 0.828% (flat CDS inputs, recovery 40%); funding spread 50 bp.

## XVA of the netting set (USD thousands, ±1 SE)

| | CVA | DVA | FCA | FBA | peak EE (USD m) | peak PFE 97.5% (USD m) |
|---|---|---|---|---|---|---|
| uncollateralised | 324.0 ± 1.8 | 174.2 ± 0.7 | 157.7 ± 0.9 | 163.3 ± 0.7 | 8.23 (5.00y) | 46.09 (5.00y) |
| VM, USD 10m threshold | 207.1 ± 0.9 | 128.5 ± 0.4 | 100.7 ± 0.4 | 120.2 ± 0.4 | 3.78 (5.00y) | 15.77 (1.04y) |
| VM, zero threshold | 41.44 ± 0.04 | 21.47 ± 0.02 | 20.25 ± 0.02 | 20.39 ± 0.02 | 4.98 (5.04y) | 23.60 (5.04y) |

## CVA by trade (uncollateralised, USD thousands)

| trade | Euler allocation | standalone |
|---|---|---|
| GBP 10y swap, receive fixed | 208.2 ± 1.5 | 248.0 ± 1.5 |
| USD 5y swap, pay fixed | -18.1 ± 0.4 | 74.9 ± 0.4 |
| 1y GBPUSD forward, sell GBP | -1.7 ± 0.1 | 10.3 ± 0.1 |
| 5y GBP/USD cross-currency swap, receive GBP | 135.7 ± 1.0 | 165.2 ± 0.9 |
| **total** | **324.0** | 498.5 (netting saves 35%) |

## Incremental CVA of a new trade (USD thousands)

| trade | standalone | incremental | incremental FCA |
|---|---|---|---|
| USD 7y swap, receive fixed | 91.5 ± 0.5 | 41.2 ± 0.5 | 20.1 ± 0.3 |
| USD 7y swap, pay fixed | 103.6 ± 0.5 | -11.3 ± 0.6 | -5.4 ± 0.3 |
| 2y GBPUSD forward, buy GBP | 26.8 ± 0.2 | 16.5 ± 0.2 | 8.2 ± 0.1 |
| 2y GBPUSD forward, sell GBP | 26.7 ± 0.1 | -8.8 ± 0.2 | -4.4 ± 0.1 |

## CVA sensitivities (central bump and revalue, USD)

| bump | netting set | ΔCVA | SE, common random numbers | SE, independent seeds |
|---|---|---|---|---|
| USD rates +1 bp | uncollateralised | 1,875 | 6 | 1,294 |
| USD rates +1 bp | VM, USD 10m threshold | 1,057 | 3 | 616 |
| GBP rates +1 bp | uncollateralised | -3,675 | 12 | 1,294 |
| GBP rates +1 bp | VM, USD 10m threshold | -2,073 | 6 | 616 |
| GBPUSD +1% | uncollateralised | 20,634 | 76 | 1,295 |
| GBPUSD +1% | VM, USD 10m threshold | 9,737 | 35 | 616 |
| GBPUSD vol +1 pt | uncollateralised | 12,491 | 176 | 1,300 |
| GBPUSD vol +1 pt | VM, USD 10m threshold | 860 | 63 | 616 |
| counterparty CDS +1 bp | uncollateralised | 3,029 | 17 | 2,588 |
| counterparty CDS +1 bp | VM, USD 10m threshold | 1,933 | 8 | 1,233 |

Hedge equivalents of the uncollateralised deltas: buy GBP 1.62m spot; pay fixed on USD 4.1m of 5y swap; receive fixed on GBP 3.5m of 10y swap.

## CVA against the counterparty's CDS spread (USD thousands)

| CDS (bp) | uncollateralised | VM, USD 10m threshold |
|---|---|---|
| 50 | 167.3 ± 0.9 | 107.1 ± 0.5 |
| 100 | 324.0 ± 1.8 | 207.1 ± 0.9 |
| 200 | 607.9 ± 3.4 | 388.1 ± 1.6 |
| 400 | 1,074.0 ± 6.0 | 684.6 ± 2.8 |

## CVA-minimising restructuring (uncollateralised)

Adding USD 7y swap, pay fixed on USD 75m and 2y GBPUSD forward, sell GBP on GBP 50m (sizes chosen on 20,000 paths, re-priced on 50,000 independent ones) moves CVA from 321.8 to 305.6 (change -16.2 ± 0.5, -5.0%); FCA changes -7.9 ± 0.2. Alone, the swap changes CVA by -11.2 ± 0.4 and the forward by -8.5 ± 0.2.

## Hedge test: the past year's daily moves replayed on today's book

252 days (2025-12-09 to 2026-12-17), 2,500 paths with common random numbers. Daily CVA change (USD): s.d. 18,355, largest 93,385. After a hedge of the key-rate (2y, 5y, 10y) and FX deltas: s.d. 899, largest 9,412. Variance removed: 99.8% (rates only 78.3%, FX only 35.7%; adding FX gamma 99.8%).

| key-rate delta (USD per bp) | value |
|---|---|
| USD 2y | -334 |
| USD 5y | 2,234 |
| USD 10y | 0 |
| GBP 2y | 307 |
| GBP 5y | -419 |
| GBP 10y | -3,612 |
| GBPUSD (USD per 1%) | 20,847 |

## Validation

- Bonds, E[D(0,t)] vs P_USD(0,t): 120 monthly dates, max |z| 1.62, max |price error| 3.6 bp of price.
- Bonds, E[D(0,t) X(t)]/X(0) vs P_GBP(0,t): 120 monthly dates, max |z| 2.06, max |price error| 12.5 bp of price.
- The same GBP check with the quanto drift switched off: max |z| 3.49, 15 of 120 dates beyond 3 SE.
- Swap EPE and ENE vs Jamshidian: 26 comparisons, max |z| 2.60, 24 within 2 SE; max relative error 1.06% (EPE).
- FX forward EPE and ENE vs Black: 22 comparisons, max |z| 1.91, 22 within 2 SE.
- Single-swap CVA (GBP 10y swap, receive fixed, annual grid): Monte Carlo 207.7 ± 0.9 vs swaption strip 208.1 (z = -0.44).
- Convergence (uncollateralised CVA, independent seeds): 2,500: 333.5 ± 8.5; 5,000: 320.5 ± 5.8; 10,000: 323.9 ± 4.2; 20,000: 318.9 ± 2.9; 40,000: 327.5 ± 2.1; 80,000: 324.5 ± 1.5.

Runtime 773 s on one core.
