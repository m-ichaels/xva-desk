# Method

All amounts are in US dollars and all expectations are under the USD risk-neutral measure unless stated. Time is in
years from the valuation date (the latest day all three sources publish: 17 December 2026).

## Market data

| input | source | use |
|---|---|---|
| GBP SONIA OIS spot curve, 1 month to 25 years | Bank of England, `latest-yield-curve-data.zip` (current month) and `oisddata.zip` (history) | GBP discount and forward curve; GBP rate history |
| US Treasury par yield curve (CMT), 1 month to 30 years | treasury.gov daily CSV, one file per year | USD curve, bootstrapped; USD rate history |
| GBPUSD spot, London 4 pm | Bank of England series XUDLUSS | spot; FX vol; correlations |

`scripts/download.py` fetches the raw files and writes `data/gbp_ois_spot.csv`, `data/usd_treasury_par.csv`, and
`data/gbpusd.csv`; `data/provenance.json` records each raw file's URL, retrieval time, size, and SHA-256, and each
derived file's date range.

**GBP curve.** The Bank's spot rates are continuously compounded: on the valuation date the spot rates at 1 to 5
years match the integral of the Bank's own instantaneous forward curve to within 0.4 bp read as continuously
compounded, and miss it by 9 to 10 bp read as annually compounded (`gbp_compounding_check` in
`data/provenance.json`). The monthly short-end sheet supplies 1 month to 5 years and the six-monthly sheet 5.5 to 25
years.

**USD curve.** Bills (up to one year) are zero-coupon with semi-annual compounding, P(T) = (1 + y/2)^(-2T). Beyond a
year every six-month point is a semi-annual par bond whose yield is interpolated linearly between published
maturities, and the discount factors are solved in sequence. The bootstrap reprices every published par bond to 1e-12.

Both curves interpolate ln P(0,T) linearly in T (piecewise-flat forwards). The USD curve is a Treasury curve standing
in for SOFR OIS, which is not free: the swap spread is ignored.

## Model

Hull-White one-factor in each currency, each fitted exactly to its own curve, and lognormal GBPUSD (X, dollars per
pound):

    r_d = phi_d + x_d,   dx_d = -a_d x_d dt + sigma_d dW_d
    r_f = phi_f + x_f,   dx_f = (-a_f x_f - rho_fX sigma_f sigma_X) dt + sigma_f dW_f
    dX / X = (r_d - r_f) dt + sigma_X dW_X

d is USD, f is GBP, and the Brownian motions have constant correlations. The term -rho_fX sigma_f sigma_X is the quanto
drift of the foreign rate under the domestic measure (Brigo and Mercurio 2006, section 12.1). With
B(t,T) = (1 - e^{-a(T-t)})/a and V(t,T) = (sigma^2/a^2) [tau - 2 B(tau) + (1 - e^{-2 a tau})/(2a)], tau = T - t,

    P(t,T) = P(0,T)/P(0,t) exp(0.5 [V(t,T) - V(0,T) + V(0,t)] - B(t,T) x(t)),
    D(0,t) = exp(-int_0^t r) = P(0,t) exp(-0.5 V(0,t) - int_0^t x),
    ln X(t) = ln X(0) + [int phi_d - int phi_f](t) + int_0^t (x_d - x_f) - 0.5 sigma_X^2 t + sigma_X W_X(t),

with int_0^t phi = -ln P(0,t) + 0.5 V(0,t). The same formula prices GBP bonds on the domestic-measure paths, because
it depends on the realised x_f only.

**Exact simulation.** The vector (x_d, int x_d, x_f, int x_f, sigma_X W_X) is Gaussian. Over a step h its conditional
mean is known in closed form (including the quanto drift) and the covariance of the five noise terms is

    Cov_ij = rho_ij sigma_i sigma_j int_0^h g_i(u) g_j(u) du,   g = e^{-a u} (state), (1 - e^{-a u})/a (integral), 1 (FX),

computed by 64-point Gauss-Legendre quadrature (exact to rounding for these integrands, and checked against the closed
forms in the tests). Each step draws five correlated normals per path through a Cholesky factor: there is no
time-discretisation error, so steps can be as long as the exposure grid needs.

## Calibration (standing in for implied data)

Swaption and FX option volatilities are not free, so the parameters come from the histories:

- **Hull-White a and sigma.** The realised normal vol of daily zero-rate changes over the past year (252 changes) at 2,
  3, 5, 7, and 10 years is matched to the model's sigma B(tau)/tau by least squares on relative errors (sigma has a
  closed form given a; a is a bounded one-dimensional search). The 1-year point is left out: anchored by the policy
  rate it moves less than the 2-year (USD 59.6 against 80.5 bp a year, GBP 83.7 against 106.4), which a one-factor
  model with positive mean reversion cannot produce, and including it drives the USD mean reversion to its lower bound
  of 0.001 (`realised_vol_1y_2y_bp` and `hull_white_fit_with_1y` in `results/run.json`).
- **GBPUSD vol.** Realised vol of daily log returns over the past year.
- **Correlations.** Weekly (Wednesday to Wednesday) changes over the past two years, because the BoE and Treasury
  curves close about four hours apart. Each week's rate-factor move is the least-squares projection of the zero-rate
  changes on the model loadings B(tau)/tau.

## Trades

The netting set is a UK corporate's hedges, all struck at market on the valuation date (the bank's side is shown):

| trade | notional | bank |
|---|---|---|
| GBP 10y SONIA OIS swap | GBP 100m | receives fixed |
| USD 5y SOFR OIS swap | USD 150m | pays fixed |
| 1y GBPUSD forward | GBP 50m | sells GBP |
| 5y fixed-fixed GBP/USD cross-currency swap with final exchange | GBP 75m / USD 95.6m | receives GBP, pays USD |

Conventions: annual periods with year fraction 1, no business-day adjustment, single-curve OIS (each floating leg pays
its own overnight rate compounded over the period), no cross-currency basis. Cash flows dated t settle before the
exposure at t.

At time t a swap's floating leg (the current period started at T_{i-1}) is worth exp(int_{T_{i-1}}^t r) - P(t,T_n): the
compounding so far comes from the simulated integral of the short rate, so mid-period exposures need no fixing
approximation. The forward is worth N [X(t) P_f(t,T) - K P_d(t,T)] and the cross-currency swap the difference of two
fixed-rate bonds, the GBP one converted at X(t).

## Exposure and collateral

Exposure dates are month ends to 10 years. Uncollateralised exposure is max(V,0) and negative exposure max(-V,0).
Under the two-way variation margin agreement the collateral held at t was called on the value one margin period of
risk (MPoR, 10 business days, taken as 14 calendar days) earlier:

    C(t) = max(V(t - MPoR) - H, 0) - max(-V(t - MPoR) - H, 0),   exposure = max(V(t) - C(t), 0),

with threshold H (USD 10m, and zero for comparison). Collateral the bank has posted counts against it if the
counterparty defaults. Under this classical model both parties keep paying trade flows during the margin period, so
for t just after a payment date the collateral still reflects the pre-payment value and the exposure spikes for one
MPoR (Andersen, Pykhtin, and Sokol 2017). A month end on a payment date moves to the day before it, and a date one day
before the end of each spike window is added, so the spike carries its true 10-day width in the CVA integral rather
than a month.

EE is the mean exposure, ENE the mean negative exposure, and PFE the 97.5% quantile across paths, with a 95%
distribution-free interval from order statistics.

## XVA

With S_c and S_b the counterparty's and the bank's survival curves, R = 40% recovery, s_F the funding spread, and
EE*(t) = E[D(0,t) max(V(t),0)] (ENE* likewise), on the exposure grid t_1 < ... < t_n (right-point weights):

    CVA = (1 - R_c) sum_i EE*(t_i)  [S_c(t_{i-1}) - S_c(t_i)]
    DVA = (1 - R_b) sum_i ENE*(t_i) [S_b(t_{i-1}) - S_b(t_i)]
    FCA = s_F sum_i EE*(t_i)  S_c(t_i) S_b(t_i) (t_i - t_{i-1})
    FBA = s_F sum_i ENE*(t_i) S_c(t_i) S_b(t_i) (t_i - t_{i-1})

Each is unilateral, exposure and default are independent (no wrong-way risk), and close-out is at the risk-free value.
The funding spread is the bank's unsecured spread, so FBA and DVA overlap; they are reported side by side, not added.

**Default curves.** Piecewise-constant hazard rates bootstrapped from CDS par spreads at 1, 3, 5, 7, and 10 years
(quarterly premiums with accrued premium on default, protection integrated weekly, on the USD curve). Free CDS quotes
are scarce, so the spreads are inputs: 100 bp flat for the counterparty and 50 bp for the bank, with a ladder from 50
to 400 bp.

**Standard errors.** Each XVA is a mean over paths of a pathwise sum, so its error is the sample standard deviation
over sqrt(N). Incremental XVA and sensitivities are differences on the same paths (common random numbers), and their
errors come from the pathwise differences.

**Allocation.** CVA_k = (1 - R_c) sum_i E[D(0,t_i) V_k(t_i) 1{V(t_i) > 0}] [S_c(t_{i-1}) - S_c(t_i)] (Euler allocation)
adds up to the netting set's CVA path by path.

**Incremental CVA.** CVA(netting set + new trade) - CVA(netting set) on the same paths: the charge for the new trade.

**Sensitivities.** Central bump and revalue on the same paths: parallel +/-1 bp on each zero curve, +/-1% GBPUSD,
+/-1 vol point, and +1 bp on the counterparty's CDS spreads (bootstrapped again). Survival curves are held fixed under
the rate bumps. The table also gives the error the same bump would have with independent seeds.

**Restructuring.** The notionals of two risk-reducing trades (a USD 7y pay-fixed swap and a 2y forward selling GBP)
that minimise the uncollateralised CVA are found by Nelder-Mead on one set of paths and re-priced on independent
paths, so the reported reduction carries no optimisation bias.

**Pricing tool.** `python -m xva price` builds a new swap at its par rate or a forward at its forward rate, adds it
to the netting set, and reports its standalone CVA and the incremental CVA, DVA, FCA, and FBA, uncollateralised and
under the margin agreement, all on common random numbers. A trade that pays on the netting set's dates is simulated
on the same grid, so on the headline's seed and path count it sees the headline's paths.

**Hedge test.** Each of the past year's daily moves (both zero curves node by node, and GBPUSD) is applied to today's
market and the CVA re-priced on the same paths. The first-order prediction is the sum of key-rate deltas (triangular
bumps at 2, 5, and 10 years in each currency) times the day's zero-rate changes at those tenors, plus the FX delta times
the day's FX return. The share of the variance of the daily CVA change that the prediction removes is the variance a
delta hedge would remove.

## Validation against closed forms

- **Bonds.** E[D(0,t)] = P_USD(0,t), and E[D(0,t) X(t)] / X(0) = P_GBP(0,t), the second only with the quanto drift:
  with it switched off, 15 of the 120 monthly dates sit more than 3 standard errors away.
- **Swap exposure.** At a reset date T_i the remaining payer swap is worth 1 - sum_j c_j P(T_i,T_j) with c_j = K and
  c_n = 1 + K, so EE*(T_i) of a payer swap is a payer swaption price, by Jamshidian's decomposition into puts on zero-
  coupon bonds; ENE* is the receiver swaption. A GBP swap's USD exposure E[D_USD X max(V,0)] equals X(0) times the
  GBP-measure swaption price. Jamshidian's prices are themselves checked against adaptive quadrature under the expiry-
  forward measure to 1e-9 in the tests.
- **FX forward exposure.** F(t) = X(t) P_f(t,T)/P_d(t,T) is lognormal and a martingale under the USD T-forward measure,
  so EE*(t) = N P_d(0,T) Black(F(0), K, v(t)) with

      v(t)^2 = int_0^t [sigma_d^2 B_d(s,T)^2 + sigma_f^2 B_f(s,T)^2 + sigma_X^2 - 2 rho_df sigma_d sigma_f B_d B_f
                        + 2 rho_dX sigma_d sigma_X B_d - 2 rho_fX sigma_f sigma_X B_f] ds.

- **Single-swap CVA.** On the annual grid, CVA equals (1 - R) times the swaption strip weighted by default probabilities.
- **Convergence.** CVA on independent seeds from 2,500 to 80,000 paths.
- **Collateral.** In the tests, for a Brownian portfolio value with zero threshold, E[max(V(t) - V(t - d), 0)] =
  s sqrt(d / 2 pi); collateral received never adds exposure path by path, and an infinite threshold gives the
  uncollateralised exposure.
