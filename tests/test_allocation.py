from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from scipy.stats import norm
from scipy.stats import t as student_t

from covopt.allocation import (
    bayesian_mean_cov_update,
    empirical_cvar,
    solve_l1_ntz_allocation,
    student_t_cvar,
)


def _diagonal_l1_closed_form(
    mu: np.ndarray,
    diag_var: np.ndarray,
    w_prev: np.ndarray,
    gamma: float,
    c_tc: np.ndarray,
) -> np.ndarray:
    """Exact soft-thresholded optimum for unconstrained diagonal covariance L1 QP."""
    marginal = mu - gamma * diag_var * w_prev
    dw = np.sign(marginal) * np.maximum(np.abs(marginal) - c_tc, 0.0) / (gamma * diag_var)
    return w_prev + dw


def test_l1_ntz_exact_zero_trade_inside_band() -> None:
    rng = np.random.default_rng(10)
    n = 12
    a = rng.standard_normal((n, n))
    cov = (a @ a.T) / n + 0.2 * np.eye(n)
    w_prev = rng.uniform(-0.1, 0.1, size=n)
    gamma = 2.0
    # Choose mu close to gamma * cov @ w_prev so marginal alpha lies strictly inside [-c_tc, c_tc].
    c_tc = 0.015
    mu = gamma * (cov @ w_prev) + rng.uniform(-0.8 * c_tc, 0.8 * c_tc, size=n)

    res = solve_l1_ntz_allocation(
        mu,
        cov,
        w_prev,
        gamma=gamma,
        c_tc=c_tc,
        w_max=0.5,
        max_gross_leverage=2.0,
    )
    assert res.converged
    assert res.turnover == 0.0
    assert np.array_equal(res.weights, w_prev)


def test_l1_ntz_matches_diagonal_closed_form_and_partial_no_trade() -> None:
    rng = np.random.default_rng(20)
    n = 10
    diag_var = rng.uniform(0.02, 0.08, size=n)
    cov = np.diag(diag_var)
    w_prev = rng.uniform(-0.15, 0.15, size=n)
    gamma = 3.0
    c_tc = np.full(n, 0.02, dtype=np.float64)

    # First 5 assets inside NTZ, last 5 outside NTZ.
    marginal = np.concatenate(
        [rng.uniform(-0.012, 0.012, size=5), rng.choice([-0.08, 0.08], size=5)]
    )
    mu = gamma * diag_var * w_prev + marginal

    expected = _diagonal_l1_closed_form(mu, diag_var, w_prev, gamma, c_tc)
    res = solve_l1_ntz_allocation(mu, cov, w_prev, gamma=gamma, c_tc=c_tc, w_max=5.0)
    assert res.converged
    assert np.allclose(res.weights, expected, atol=1e-6)
    assert np.all(np.abs(res.trade[:5]) < 1e-10)
    assert np.all(np.abs(res.trade[5:]) > 0.05)

    # Verify solver scale-invariance on daily-scale returns (cov ~ 1e-4, mu ~ 1e-3, c_tc ~ 5e-4).
    daily_var = diag_var / 252.0
    daily_tc = np.full(n, 5e-4, dtype=np.float64)
    daily_marg = np.concatenate(
        [rng.uniform(-3e-4, 3e-4, size=5), rng.choice([-2.5e-3, 2.5e-3], size=5)]
    )
    daily_mu = 10.0 * daily_var * w_prev + daily_marg
    expected_daily = _diagonal_l1_closed_form(daily_mu, daily_var, w_prev, 10.0, daily_tc)
    res_daily = solve_l1_ntz_allocation(
        daily_mu, np.diag(daily_var), w_prev, gamma=10.0, c_tc=daily_tc, w_max=5.0
    )
    assert res_daily.converged
    assert np.allclose(res_daily.weights, expected_daily, atol=1e-6)


def test_l1_ntz_respects_box_gross_and_net_constraints_and_optimality() -> None:
    rng = np.random.default_rng(30)
    n = 15
    a = rng.standard_normal((n, n))
    cov = 0.04 * ((a @ a.T) / n + 0.3 * np.eye(n))
    mu = rng.normal(0.03, 0.05, size=n)
    w_prev = rng.uniform(-0.1, 0.1, size=n)

    res = solve_l1_ntz_allocation(
        mu,
        cov,
        w_prev,
        gamma=2.5,
        c_tc=0.002,
        w_max=0.20,
        max_gross_leverage=1.5,
        net_exposure_bounds=(-0.15, 0.15),
    )
    assert res.converged
    assert np.all(np.abs(res.weights) <= 0.20 + 1e-6)
    assert res.gross_leverage <= 1.5 + 1e-6
    assert -0.15 - 1e-6 <= res.net_exposure <= 0.15 + 1e-6

    # Target net exposure equality constraint (long-only sum-to-one portfolio).
    res_lo = solve_l1_ntz_allocation(
        mu,
        cov,
        np.full(n, 1.0 / n),
        gamma=2.5,
        c_tc=0.001,
        w_min=0.0,
        w_max=0.25,
        target_net_exposure=1.0,
    )
    assert res_lo.converged
    assert np.all(res_lo.weights >= -1e-6)
    assert np.all(res_lo.weights <= 0.25 + 1e-6)
    assert abs(res_lo.net_exposure - 1.0) <= 1e-6

    # Verify no feasible local perturbation improves exact objective on res.
    def obj(w: np.ndarray) -> float:
        return float(np.dot(mu, w) - 0.5 * 2.5 * (w @ cov @ w) - 0.002 * np.sum(np.abs(w - w_prev)))

    for _ in range(300):
        step = rng.normal(0.0, 0.01, size=n)
        cand = res.weights + step
        if (
            np.all(np.abs(cand) <= 0.20)
            and float(np.sum(np.abs(cand))) <= 1.5
            and -0.15 <= float(np.sum(cand)) <= 0.15
        ):
            assert obj(cand) <= res.objective + 1e-6


def test_l1_ntz_reduces_turnover_monotonically_with_cost() -> None:
    rng = np.random.default_rng(40)
    n = 12
    a = rng.standard_normal((n, n))
    cov = 0.0002 * ((a @ a.T) / n + 0.25 * np.eye(n))
    w_prev = rng.uniform(-0.10, 0.10, size=n)
    mu = rng.normal(0.0, 0.0012, size=n)

    turnovers = []
    for bps in (0.0, 2.0, 5.0, 10.0, 20.0):
        res = solve_l1_ntz_allocation(
            mu,
            cov,
            w_prev,
            gamma=12.0,
            c_tc=bps * 1e-4,
            w_max=0.35,
            max_gross_leverage=1.5,
        )
        assert res.converged
        turnovers.append(res.turnover)

    for earlier, later in zip(turnovers[:-1], turnovers[1:], strict=True):
        assert later <= earlier + 1e-6
    assert turnovers[-1] < 0.5 * turnovers[0]


def test_student_t_cvar_matches_monte_carlo_and_gaussian_limit() -> None:
    rng = np.random.default_rng(50)
    n_mc = 400_000
    cases = [
        (0.0005, 0.012, 4.0, 0.95, False),
        (-0.001, 0.020, 5.0, 0.99, False),
        (0.0002, 0.015, 6.0, 0.95, True),
        (0.0, 0.010, 10.0, 0.975, True),
    ]
    for loc, scale, df, alpha, scale_is_std in cases:
        analytic = student_t_cvar(
            loc=loc,
            scale=scale,
            df=df,
            alpha=alpha,
            scale_is_std=scale_is_std,
        )
        t_scale = scale * np.sqrt((df - 2.0) / df) if scale_is_std else scale
        draws = student_t.rvs(df=df, loc=loc, scale=t_scale, size=n_mc, random_state=rng)
        mc = empirical_cvar(draws, alpha=alpha)
        rel_err = abs(mc - analytic) / abs(analytic)
        assert rel_err < 0.015

    # Gaussian limit as df -> large.
    alpha = 0.95
    gaussian_cvar = float(norm.pdf(norm.ppf(alpha)) / (1.0 - alpha))
    t_large = student_t_cvar(loc=0.0, scale=1.0, df=10000.0, alpha=alpha, scale_is_std=True)
    assert np.isclose(t_large, gaussian_cvar, rtol=1e-3)


def test_empirical_cvar_matches_rockafellar_uryasev_optimization() -> None:
    rng = np.random.default_rng(60)
    for n, alpha in [(25, 0.95), (100, 0.95), (37, 0.90)]:
        rets = rng.standard_normal(n)
        losses = -rets
        ru = minimize_scalar(
            lambda v, ls=losses, a=alpha: v + float(np.mean(np.maximum(ls - v, 0.0))) / (1.0 - a),
            bounds=(float(losses.min()) - 1.0, float(losses.max()) + 1.0),
            method="bounded",
            options={"xatol": 1e-12},
        )
        assert np.isclose(empirical_cvar(rets, alpha=alpha), float(ru.fun), atol=1e-9)


def test_bayesian_mean_cov_update_invariants_and_scalar_nig() -> None:
    rng = np.random.default_rng(70)
    n = 4
    true_mu = np.array([0.002, -0.001, 0.003, 0.0005])
    a = rng.standard_normal((n, n))
    true_cov = 0.0004 * ((a @ a.T) / n + np.eye(n))

    prior_mu = np.zeros(n)
    prior_cov = 0.0008 * np.eye(n)
    kappa0 = 20.0
    nu0 = 30.0

    # Zero observations returns exact prior.
    res0 = bayesian_mean_cov_update(
        prior_mu,
        prior_cov,
        np.empty((0, n)),
        prior_mean_strength=kappa0,
        prior_cov_df=nu0,
    )
    assert np.allclose(res0.posterior_mean, prior_mu)
    assert np.allclose(res0.posterior_cov, prior_cov)
    assert np.allclose(res0.predictive_cov, ((kappa0 + 1.0) / kappa0) * prior_cov)

    # Sequential updating equals single-batch updating to machine precision.
    obs = rng.multivariate_normal(true_mu, true_cov, size=50)
    batch = bayesian_mean_cov_update(
        prior_mu,
        prior_cov,
        obs,
        prior_mean_strength=kappa0,
        prior_cov_df=nu0,
    )
    step1 = bayesian_mean_cov_update(
        prior_mu,
        prior_cov,
        obs[:18],
        prior_mean_strength=kappa0,
        prior_cov_df=nu0,
    )
    step2 = bayesian_mean_cov_update(
        step1.posterior_mean,
        step1.posterior_cov,
        obs[18:],
        prior_mean_strength=step1.posterior_mean_strength,
        prior_cov_df=step1.posterior_cov_df,
    )
    assert np.allclose(step2.posterior_mean, batch.posterior_mean, atol=1e-12)
    assert np.allclose(step2.posterior_cov, batch.posterior_cov, atol=1e-12)
    assert np.allclose(step2.predictive_cov, batch.predictive_cov, atol=1e-12)
    assert np.isclose(step2.predictive_df, batch.predictive_df, atol=1e-12)

    # Exact 1D reduction to Normal-Inverse-Gamma posterior.
    x1 = rng.normal(0.01, 0.05, size=35)
    mu0_1d = 0.002
    var0_1d = 0.004
    k0_1d = 10.0
    nu0_1d = 14.0
    res1d = bayesian_mean_cov_update(
        np.array([mu0_1d]),
        np.array([[var0_1d]]),
        x1,
        prior_mean_strength=k0_1d,
        prior_cov_df=nu0_1d,
    )
    # In 1D, NIW(nu0, psi0) matches NIG(alpha0 = nu0 / 2, beta0 = (alpha0 - 1) * var0).
    alpha0 = 0.5 * nu0_1d
    beta0 = (alpha0 - 1.0) * var0_1d
    t_n = x1.size
    xbar = float(np.mean(x1))
    alpha_n = alpha0 + 0.5 * t_n
    sse = float(np.sum((x1 - xbar) ** 2))
    beta_n = beta0 + 0.5 * sse + 0.5 * (k0_1d * t_n / (k0_1d + t_n)) * (xbar - mu0_1d) ** 2
    expected_var = beta_n / (alpha_n - 1.0)
    expected_mu = (k0_1d * mu0_1d + t_n * xbar) / (k0_1d + t_n)
    assert np.isclose(res1d.posterior_mean[0], expected_mu, atol=1e-12)
    assert np.isclose(res1d.posterior_cov[0, 0], expected_var, atol=1e-12)


def test_allocation_validation_errors() -> None:
    with pytest.raises(ValueError):
        solve_l1_ntz_allocation(np.ones(3), np.eye(3), np.zeros(3), gamma=-1.0)
    with pytest.raises(ValueError):
        student_t_cvar(df=1.0, scale=1.0)
    with pytest.raises(ValueError):
        empirical_cvar(np.array([]))
    with pytest.raises(ValueError):
        bayesian_mean_cov_update(
            np.zeros(3),
            np.eye(3),
            np.zeros((5, 3)),
            prior_mean_strength=5.0,
            prior_cov_df=3.0,
        )
