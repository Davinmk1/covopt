# covopt

Numerical Python library for high-dimensional covariance estimation, matrix projection, and turnover-constrained convex optimization.

## Modules

- `covopt.projection`
  - `nearest_correlation_matrix`: Higham (2002) alternating projections with Dykstra correction for the Frobenius-norm nearest symmetric positive-semidefinite correlation matrix (`diag == 1`, `eigvals >= min_eig`).
  - `nearest_psd_matrix`: Exact spectral projection `V max(lambda, min_eig) V^T`.
- `covopt.denoising`
  - `rmt_denoise_covariance`, `marchenko_pastur_pdf`: Marchenko-Pastur eigenvalue bulk fitting via integrated L2 density minimization, signal spike separation above `lambda_+ = sigma^2 (1 + sqrt(q))^2`, and trace-preserving constant-residual or targeted-shrinkage denoising.
  - `ledoit_wolf_shrinkage`: Closed-form Ledoit-Wolf (2004) analytical linear shrinkage toward scaled-identity or constant-correlation targets.
  - `nco_weights`: Nested Clustered Optimization (Lopez de Prado 2019) using hierarchical clustering on correlation distance `sqrt(0.5 * (1 - rho))`, intra-cluster optimization, and reduced inter-cluster optimization.
- `covopt.allocation`
  - `solve_l1_ntz_allocation`: Garleanu-Pedersen L1 no-trade-zone convex quadratic optimizer maximizing `mu^T w - (gamma / 2) w^T Sigma w - c_tc^T |w - w_prev|` subject to box, gross leverage (`sum(|w|) <= L_max`), and net exposure constraints via split-variable smooth QP (`u^+, u^- >= 0`) with exact analytical gradients.
  - `student_t_cvar`, `empirical_cvar`: Exact closed-form Student-t Expected Shortfall (CVaR) and discrete Rockafellar-Uryasev empirical CVaR.
  - `bayesian_mean_cov_update`: Conjugate Normal-Inverse-Wishart (1D Normal-Inverse-Gamma) posterior and predictive covariance update fusing prior statistics with out-of-sample observations.

## Installation

```bash
python -m venv .venv
.venv/Scripts/pip install -e ".[dev]"
```

## Quick Example

```python
import numpy as np
from covopt import (
    ledoit_wolf_shrinkage,
    nco_weights,
    nearest_correlation_matrix,
    rmt_denoise_covariance,
    solve_l1_ntz_allocation,
)

rng = np.random.default_rng(0)
returns = rng.normal(0.0, 0.015, size=(240, 40))
sample_cov = np.cov(returns, rowvar=False, ddof=1)

rmt = rmt_denoise_covariance(sample_cov, n_obs=240)
lw = ledoit_wolf_shrinkage(returns, target="constant_correlation")
nco = nco_weights(sample_cov)

proj = nearest_correlation_matrix(rmt.correlation, min_eig=1e-8)

alloc = solve_l1_ntz_allocation(
    mu=rng.normal(0.0, 0.001, size=40),
    cov=rmt.covariance,
    w_prev=np.zeros(40),
    gamma=10.0,
    c_tc=5e-4,
    w_max=0.15,
    max_gross_leverage=1.5,
)
```

## Empirical Benchmarks

Reproduce all numbers and figures from scratch:

```bash
python benchmarks/run_benchmarks.py
```

Raw outputs are written to `figures/benchmark_results.json`.

### 1. Marchenko-Pastur Denoising and Out-of-Sample Covariance Estimation

5-sector factor covariance (`N = 80`, `T = 240`, `q = 1/3`, 200 Monte Carlo trials, oracle minimum-variance annualized volatility `5.11%`). RMT recovers all 5 signal spikes across every trial (`mean_signals_detected = 5.0`, representative fit `sigma^2 = 0.659`, `lambda_+ = 1.640`).

| Estimator | OOS Min-Var Vol (%) | Relative Frobenius Error |
|---|---:|---:|
| Sample Covariance | 6.27 +/- 0.19 | 0.273 +/- 0.017 |
| Ledoit-Wolf (Const. Corr.) | 5.69 +/- 0.09 | 0.254 +/- 0.016 |
| RMT Denoised (Constant Residual) | 5.46 +/- 0.07 | 0.238 +/- 0.018 |
| NCO (5 clusters) | 5.46 +/- 0.06 | -- |

![Marchenko-Pastur spectral separation and 200-trial OOS benchmark](figures/rmt_and_oos_cov.png)

### 2. L1 No-Trade-Zone Turnover Frontier

500-step multi-period rebalancing (`N = 12`, `gamma = 12`, `|w_i| <= 0.25`, `sum(|w|) <= 1.5`) driven by an AR(1) expected-return signal (`phi = 0.88`) with daily forecast noise.

| One-way Cost (bps) | Naive Net Sharpe | L1 NTZ Net Sharpe | Naive Daily L1 Turnover | L1 NTZ Daily L1 Turnover | Turnover Reduction |
|---:|---:|---:|---:|---:|---:|
| 0 | 2.82 | 2.82 | 1.50 | 1.50 | 0.0% |
| 2 | 2.13 | 2.57 | 1.50 | 1.19 | 20.8% |
| 5 | 1.08 | 2.71 | 1.50 | 0.78 | 47.9% |
| 8 | 0.04 | 2.71 | 1.50 | 0.51 | 65.9% |
| 12 | -1.35 | 2.54 | 1.50 | 0.28 | 81.3% |
| 16 | -2.74 | 2.71 | 1.50 | 0.15 | 90.0% |
| 20 | -4.12 | 1.37 | 1.50 | 0.09 | 93.8% |

![L1 No-Trade-Zone net Sharpe and turnover frontier](figures/ntz_turnover_frontier.png)

## Verification

```bash
ruff check src tests benchmarks
pytest -v
```

## References

- Higham, N. J. (2002). Computing the nearest correlation matrix: a problem from finance. *IMA Journal of Numerical Analysis*, 22(3), 329-343.
- Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*, 88(2), 365-411.
- Ledoit, O., & Wolf, M. (2004). Honey, I shrunk the sample covariance matrix. *Journal of Portfolio Management*, 30(4), 110-119.
- Marchenko, V. A., & Pastur, L. A. (1967). Distribution of eigenvalues for some sets of random matrices. *Mathematics of the USSR-Sbornik*, 1(4), 457-483.
- Garleanu, N., & Pedersen, L. H. (2013). Dynamic trading with predictable returns and transaction costs. *Journal of Finance*, 68(6), 2309-2340.
- Lopez de Prado, M. (2019). A robust estimator of the efficient frontier. *SSRN 3469961*.
- Rockafellar, R. T., & Uryasev, S. (2002). Conditional value-at-risk for general loss distributions. *Journal of Banking & Finance*, 26(7), 1443-1471.

## License

MIT License. Copyright (c) 2026 Davin Kaufmann.
