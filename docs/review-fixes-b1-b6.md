# Fixes for review findings B1–B6: results

Review report: `dltmle-review-report.md` (independent review of PR #1 @ 5dfae34).
This page compares 100-replicate simulations **before** (5dfae34, the reviewer's CSVs) and
**after** the fixes (55fdc0a; later commits are docs only), on the same data and seeds.

## Setup (identical to the review's §4)

- `bin`: `example_dgp`, τ=5, binary, censoring, n=1000; static a=1 / a=0.
  The pooled g is misspecified at t=0 (different treatment equation at t=0).
- `binaug`: same DGP, L augmented with `[1(t=0), W·1(t=0), L·1(t=0)]`, so the pooled g
  (linear estimator and reference) is correctly specified. n=1000.
- `cat`: `example_dgp_categorical`, τ=3, J=3, K=3, n=2000; static s0 / s2,
  dynamic (class 2 if L_0>0 else 0), stochastic (0.2/0.3/0.5).
- deep: dim 16, 1 layer, 2 heads, dropout 0, lr 1e-3, 50 epochs, batch 128.
- linear: package defaults (after: Newton/IRLS MLE + fitted-Q iteration; before: 200 epochs Adam).
- `ref_ltmle`: textbook ICE-LTMLE (pooled multinomial g by MLE, time-specific Q, time-specific ε,
  weights clipped at 100). `ref_ipw`: Horvitz–Thompson. Reference rows are unchanged (same code, data, seeds).
- Truth by Monte Carlo (2·10⁶ subjects, no censoring). 100 replicates per cell; cover = 95% Wald CI.
- CPU, 9 worker processes, 1 torch thread each. Scripts and raw CSVs: this directory
  (`sim.py`, `refltmle.py`, `batch.py`, `compare.py`; `before/`, `after/`).
  Reproduce: `python batch.py bin 1000 100 deep,linear after/bin1000.csv 9`, then `python compare.py`.

## Tables

### bin

| reg | estimator | version | truth | mean | bias | MCSE | emp SD | mean SE | cover | RMSE |
|---|---|---|---|---|---|---|---|---|---|---|
| a0 | deep | before | 0.2226 | 0.2690 | +0.0464 | 0.0034 | 0.0340 | 0.0243 | 0.52 | 0.0574 |
| a0 | deep | after | 0.2226 | 0.2244 | +0.0018 | 0.0027 | 0.0274 | 0.0247 | 0.90 | 0.0273 |
| a0 | linear | before | 0.2226 | 0.1520 | -0.0707 | 0.0020 | 0.0198 | 0.0394 | 0.64 | 0.0733 |
| a0 | linear | after | 0.2226 | 0.2421 | +0.0195 | 0.0027 | 0.0267 | 0.0263 | 0.90 | 0.0330 |
| a0 | ref_ltmle | ref | 0.2226 | 0.2246 | +0.0020 | 0.0023 | 0.0227 | 0.0263 | 0.97 | 0.0227 |
| a0 | ref_ipw | ref | 0.2226 | 0.2270 | +0.0044 | 0.0027 | 0.0267 | – | – | 0.0269 |
| a1 | deep | before | 0.0338 | 0.0517 | +0.0179 | 0.0015 | 0.0145 | 0.0094 | 0.53 | 0.0230 |
| a1 | deep | after | 0.0338 | 0.0349 | +0.0011 | 0.0010 | 0.0095 | 0.0095 | 0.92 | 0.0096 |
| a1 | linear | before | 0.0338 | 0.0291 | -0.0047 | 0.0008 | 0.0076 | 0.0146 | 0.99 | 0.0089 |
| a1 | linear | after | 0.0338 | 0.0333 | -0.0005 | 0.0009 | 0.0086 | 0.0155 | 0.99 | 0.0086 |
| a1 | ref_ltmle | ref | 0.0338 | 0.0339 | +0.0001 | 0.0009 | 0.0090 | 0.0155 | 0.99 | 0.0089 |
| a1 | ref_ipw | ref | 0.0338 | 0.0582 | +0.0244 | 0.0015 | 0.0155 | – | – | 0.0289 |

### binaug

| reg | estimator | version | truth | mean | bias | MCSE | emp SD | mean SE | cover | RMSE |
|---|---|---|---|---|---|---|---|---|---|---|
| a0 | linear | before | 0.2226 | 0.1926 | -0.0301 | 0.0027 | 0.0266 | 0.0406 | 0.92 | 0.0400 |
| a0 | linear | after | 0.2226 | 0.2235 | +0.0009 | 0.0026 | 0.0262 | 0.0256 | 0.95 | 0.0261 |
| a0 | ref_ltmle | ref | 0.2226 | 0.2240 | +0.0014 | 0.0028 | 0.0277 | 0.0256 | 0.90 | 0.0276 |
| a0 | ref_ipw | ref | 0.2226 | 0.2244 | +0.0017 | 0.0029 | 0.0287 | – | – | 0.0286 |
| a1 | linear | before | 0.0338 | 0.0280 | -0.0058 | 0.0008 | 0.0078 | 0.0128 | 0.91 | 0.0097 |
| a1 | linear | after | 0.0338 | 0.0336 | -0.0002 | 0.0009 | 0.0091 | 0.0099 | 0.92 | 0.0090 |
| a1 | ref_ltmle | ref | 0.0338 | 0.0340 | +0.0002 | 0.0010 | 0.0097 | 0.0099 | 0.91 | 0.0096 |
| a1 | ref_ipw | ref | 0.0338 | 0.0340 | +0.0002 | 0.0010 | 0.0098 | – | – | 0.0097 |

### cat

| reg | estimator | version | truth | mean | bias | MCSE | emp SD | mean SE | cover | RMSE |
|---|---|---|---|---|---|---|---|---|---|---|
| dyn | deep | before | 0.0842 | 0.0930 | +0.0088 | 0.0024 | 0.0240 | 0.0188 | 0.89 | 0.0255 |
| dyn | deep | after | 0.0842 | 0.0909 | +0.0068 | 0.0024 | 0.0236 | 0.0188 | 0.88 | 0.0245 |
| dyn | linear | before | 0.0842 | 0.0882 | +0.0040 | 0.0019 | 0.0193 | 0.0167 | 0.88 | 0.0196 |
| dyn | linear | after | 0.0842 | 0.0886 | +0.0044 | 0.0022 | 0.0217 | 0.0189 | 0.88 | 0.0220 |
| dyn | ref_ltmle | ref | 0.0842 | 0.0890 | +0.0048 | 0.0024 | 0.0236 | 0.0190 | 0.88 | 0.0240 |
| dyn | ref_ipw | ref | 0.0842 | 0.0865 | +0.0023 | 0.0023 | 0.0231 | – | – | 0.0231 |
| s0 | deep | before | 0.1435 | 0.1476 | +0.0041 | 0.0010 | 0.0104 | 0.0097 | 0.93 | 0.0111 |
| s0 | deep | after | 0.1435 | 0.1454 | +0.0019 | 0.0010 | 0.0104 | 0.0097 | 0.93 | 0.0106 |
| s0 | linear | before | 0.1435 | 0.1437 | +0.0002 | 0.0011 | 0.0105 | 0.0101 | 0.93 | 0.0105 |
| s0 | linear | after | 0.1435 | 0.1444 | +0.0009 | 0.0010 | 0.0102 | 0.0097 | 0.94 | 0.0102 |
| s0 | ref_ltmle | ref | 0.1435 | 0.1447 | +0.0012 | 0.0010 | 0.0105 | 0.0097 | 0.93 | 0.0105 |
| s0 | ref_ipw | ref | 0.1435 | 0.1447 | +0.0012 | 0.0011 | 0.0105 | – | – | 0.0105 |
| s2 | deep | before | 0.0331 | 0.0405 | +0.0074 | 0.0026 | 0.0258 | 0.0203 | 0.80 | 0.0267 |
| s2 | deep | after | 0.0331 | 0.0389 | +0.0058 | 0.0025 | 0.0250 | 0.0203 | 0.79 | 0.0255 |
| s2 | linear | before | 0.0331 | 0.0334 | +0.0003 | 0.0022 | 0.0220 | 0.0186 | 0.77 | 0.0219 |
| s2 | linear | after | 0.0331 | 0.0372 | +0.0041 | 0.0024 | 0.0241 | 0.0206 | 0.79 | 0.0243 |
| s2 | ref_ltmle | ref | 0.0331 | 0.0382 | +0.0051 | 0.0026 | 0.0255 | 0.0206 | 0.78 | 0.0259 |
| s2 | ref_ipw | ref | 0.0331 | 0.0367 | +0.0036 | 0.0025 | 0.0251 | – | – | 0.0252 |
| sto | deep | before | 0.0658 | 0.0706 | +0.0048 | 0.0028 | 0.0280 | 0.0202 | 0.87 | 0.0282 |
| sto | deep | after | 0.0658 | 0.0686 | +0.0028 | 0.0027 | 0.0274 | 0.0202 | 0.86 | 0.0274 |
| sto | linear | before | 0.0658 | 0.0792 | +0.0134 | 0.0029 | 0.0294 | 0.0156 | 0.79 | 0.0322 |
| sto | linear | after | 0.0658 | 0.0674 | +0.0016 | 0.0024 | 0.0241 | 0.0199 | 0.86 | 0.0240 |
| sto | ref_ltmle | ref | 0.0658 | 0.0651 | -0.0007 | 0.0026 | 0.0255 | 0.0196 | 0.80 | 0.0254 |
| sto | ref_ipw | ref | 0.0658 | 0.0594 | -0.0064 | 0.0024 | 0.0243 | – | – | 0.0250 |

## Reading the tables

- **deep (B1)**: bias on `bin` falls from +0.046 / +0.018 (52–53% coverage) to +0.0018 / +0.0011
  (within 1 MCSE; coverage 0.90 / 0.92), identical to the reviewer's "deepfix" variant. On `cat`
  every regime's bias drops by ≈0.002; the remaining bias equals the reference ICE-LTMLE's.
- **linear (B6)**: with correctly specified g (`binaug`) the bias goes from −0.030 (11 MCSE) /
  −0.006 to +0.0009 / −0.0002 and the SE matches the empirical SD (0.0256 vs 0.0262; before 0.041 vs 0.027).
  On `cat`/`sto` the review's suspicious linear bias (+0.0134, 4.6 MCSE, SE 0.0156 vs SD 0.0294)
  is gone: +0.0016, SE 0.0199 vs SD 0.0241, like the reference.
- linear on `bin` a=0 still has +0.0195 (7 MCSE): there **both** working models are misspecified
  (pooled g misses the t=0 treatment equation; the pooled Q shares slopes across t), so
  double robustness does not apply. The reference is unbiased because its time-specific Q is
  nearly correct. With correct g (`binaug`) the linear estimator is unbiased.

## Review §2 ("suspicious") after the fixes

1. **Deep SE underestimation**: largely resolved. Most of the gap came from B1: before, emp SD
   0.034 vs mean SE 0.024 (a=0); after, 0.0274 vs 0.0247 (ratio 0.90), and 0.0095 vs 0.0095 for
   a=1. The remaining ~10% gap / 90% coverage at a=0 fits the missing cross-fitting
   (same sample for fitting and evaluation) and finite-sample effects. Cross-fitting is out of scope.
2. **Linear bias for the stochastic regime**: resolved (above). The cause was the non-converged
   SGD g (and Q without time terms), not common vs time-specific ε: the fixed linear estimator
   equals an independent implementation with common ε to 2e-5 (`tests/test_linear_mle.py`).
3. **Linear Q has no time information**: fixed (time indicators; B6).
4. **`tune` validation loss** (self-referential TD loss, observed treatment as g*): not changed
   (out of scope); `tune` now honours `censoring_timing` (B5).
5. **Stopping rule**: computed on the corrected D* (Q from the target head). `tests/test_targeting.py`
   checks |P_n D*|/se < 1/log n with D* recomputed by hand from the target head.
6. **Dropout in TD targets**: not changed / not measured.
7. **Positivity of the categorical DGP**: under-coverage for s2 / dyn / sto (0.79–0.88) is shared
   by all estimators including the reference. The new per-time regime-probability and
   per-follower weight diagnostics now warn on these regimes (s1/s2/dyn).

## Slow tests (`pytest --runslow tests/test_coverage_slow.py`)

- deep, binaug, a=0, n=1000, 100 reps (FAST hparams): |bias| < 3 MCSE and coverage ≥ 0.85 — passed (20 min CPU).
- linear, binaug, n=1000, 200 reps: the review's proposed band [0.91, 0.98] failed, but the
  textbook ICE-LTMLE fails it identically on the same data (a=0: linear 0.990 / reference 0.990;
  a=1: 0.885 / 0.880; linear bias +0.0016 (MCSE 0.0015) and −0.0003 (0.0007)). The test now requires
  |bias| < 3 MCSE, |coverage − reference coverage| ≤ 0.05, coverage ≥ 0.85 and mean SE / emp SD
  in [0.8, 1.3] — passed.
