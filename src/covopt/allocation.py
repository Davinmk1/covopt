from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.stats import t as student_t

from covopt.projection import nearest_psd_matrix


@dataclass(frozen=True)
class AllocationResult:
    """Result of L1 no-trade-zone convex portfolio optimization."""

    weights: np.ndarray
    trade: np.ndarray
    turnover: float
    objective: float
    gross_leverage: float
    net_exposure: float
    converged: bool
    iterations: int


@dataclass(frozen=True)
class BayesianUpdateResult:
    """Conjugate Normal-Inverse-Wishart (scalar Normal-Inverse-Gamma) posterior update."""

    posterior_mean: np.ndarray
    posterior_cov: np.ndarray
    predictive_cov: np.ndarray
    predictive_df: float
    posterior_mean_strength: float
    posterior_cov_df: float


def _broadcast_asset_vector(val: float | np.ndarray, n: int, name: str) -> np.ndarray:
    arr = np.asarray(val, dtype=np.float64)
    if arr.ndim == 0:
        out = np.full(n, float(arr), dtype=np.float64)
    elif arr.shape == (n,):
        out = arr.copy()
    else:
        raise ValueError(f"{name} must be a scalar or shape ({n},), got {arr.shape}")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite values")
    return out


def solve_l1_ntz_allocation(
    mu: np.ndarray,
    cov: np.ndarray,
    w_prev: np.ndarray,
    *,
    gamma: float = 1.0,
    c_tc: float | np.ndarray = 0.0,
    w_max: float | np.ndarray = 1.0,
    w_min: float | np.ndarray | None = None,
    max_gross_leverage: float | None = None,
    net_exposure_bounds: tuple[float, float] | None = None,
    target_net_exposure: float | None = None,
    tol: float = 1e-12,
    max_iter: int = 500,
) -> AllocationResult:
    """Solve Garleanu-Pedersen L1 turnover-penalized mean-variance optimization.

    Maximizes:
        mu^T w - (gamma / 2) * w^T cov w - sum_i c_tc_i * |w_i - w_prev_i|
    subject to box, gross leverage (sum(|w_i|) <= L_max), and net exposure constraints,
    via an exact split-variable smooth convex QP solved with SLSQP and analytical gradients.
    """
    mu_arr = np.asarray(mu, dtype=np.float64)
    cov_arr = np.asarray(cov, dtype=np.float64)
    w_prev_arr = np.asarray(w_prev, dtype=np.float64)

    if mu_arr.ndim != 1 or mu_arr.size == 0:
        raise ValueError(f"mu must be a non-empty 1D array, got shape {mu_arr.shape}")
    n = mu_arr.size
    if cov_arr.shape != (n, n):
        raise ValueError(f"cov must have shape ({n}, {n}), got {cov_arr.shape}")
    if w_prev_arr.shape != (n,):
        raise ValueError(f"w_prev must have shape ({n},), got {w_prev_arr.shape}")
    if not (
        np.all(np.isfinite(mu_arr))
        and np.all(np.isfinite(cov_arr))
        and np.all(np.isfinite(w_prev_arr))
    ):
        raise ValueError("mu, cov, and w_prev must contain only finite values")
    if gamma <= 0.0:
        raise ValueError(f"gamma must be strictly positive, got {gamma}")

    tc = _broadcast_asset_vector(c_tc, n, "c_tc")
    if np.any(tc < 0.0):
        raise ValueError("c_tc must be non-negative")

    upper = _broadcast_asset_vector(w_max, n, "w_max")
    lower = -upper if w_min is None else _broadcast_asset_vector(w_min, n, "w_min")
    if np.any(lower > upper):
        raise ValueError("w_min must be <= w_max for every asset")
    if max_gross_leverage is not None and max_gross_leverage < 0.0:
        raise ValueError(f"max_gross_leverage must be non-negative, got {max_gross_leverage}")
    if net_exposure_bounds is not None and target_net_exposure is not None:
        raise ValueError("Specify at most one of net_exposure_bounds or target_net_exposure")
    if net_exposure_bounds is not None and net_exposure_bounds[0] > net_exposure_bounds[1]:
        raise ValueError("net_exposure_bounds must satisfy low <= high")

    sigma = 0.5 * (cov_arr + cov_arr.T)
    if float(np.linalg.eigvalsh(sigma)[0]) < 0.0:
        sigma = nearest_psd_matrix(sigma, min_eig=0.0)

    def eval_objective(w: np.ndarray) -> float:
        return float(
            np.dot(mu_arr, w)
            - 0.5 * gamma * float(w @ sigma @ w)
            - float(np.dot(tc, np.abs(w - w_prev_arr)))
        )

    def is_feasible(w: np.ndarray, eps: float = 1e-9) -> bool:
        if np.any(w < lower - eps) or np.any(w > upper + eps):
            return False
        if max_gross_leverage is not None and float(np.sum(np.abs(w))) > max_gross_leverage + eps:
            return False
        net = float(np.sum(w))
        if target_net_exposure is not None and abs(net - target_net_exposure) > eps:
            return False
        return net_exposure_bounds is None or (
            net_exposure_bounds[0] - eps <= net <= net_exposure_bounds[1] + eps
        )

    # Exact KKT fast path: if w_prev is feasible and marginal utility lies within [-c_tc, c_tc],
    # zero trade is the unique global optimum.
    marginal_alpha = mu_arr - gamma * (sigma @ w_prev_arr)
    if is_feasible(w_prev_arr, eps=1e-12) and np.all(np.abs(marginal_alpha) <= tc + 1e-15):
        w_opt = w_prev_arr.copy()
        return AllocationResult(
            weights=w_opt,
            trade=np.zeros(n, dtype=np.float64),
            turnover=0.0,
            objective=eval_objective(w_opt),
            gross_leverage=float(np.sum(np.abs(w_opt))),
            net_exposure=float(np.sum(w_opt)),
            converged=True,
            iterations=0,
        )

    # Decision vector x = [u_pos, u_neg, a] with gross cap, else [u_pos, u_neg].
    use_abs_aux = max_gross_leverage is not None
    n_vars = 3 * n if use_abs_aux else 2 * n
    eye = np.eye(n, dtype=np.float64)

    ineq_rows: list[np.ndarray] = []
    ineq_rhs: list[np.ndarray] = []

    # w_prev + u_pos - u_neg >= lower  <=>  u_pos - u_neg >= lower - w_prev
    box_lo = np.zeros((n, n_vars), dtype=np.float64)
    box_lo[:, :n] = eye
    box_lo[:, n : 2 * n] = -eye
    ineq_rows.append(box_lo)
    ineq_rhs.append(lower - w_prev_arr)

    # w_prev + u_pos - u_neg <= upper  <=>  -u_pos + u_neg >= w_prev - upper
    box_hi = np.zeros((n, n_vars), dtype=np.float64)
    box_hi[:, :n] = -eye
    box_hi[:, n : 2 * n] = eye
    ineq_rows.append(box_hi)
    ineq_rhs.append(w_prev_arr - upper)

    if use_abs_aux:
        assert max_gross_leverage is not None
        # a - (w_prev + u_pos - u_neg) >= 0  <=>  -u_pos + u_neg + a >= w_prev
        abs_pos = np.zeros((n, n_vars), dtype=np.float64)
        abs_pos[:, :n] = -eye
        abs_pos[:, n : 2 * n] = eye
        abs_pos[:, 2 * n :] = eye
        ineq_rows.append(abs_pos)
        ineq_rhs.append(w_prev_arr)

        # a + (w_prev + u_pos - u_neg) >= 0  <=>  u_pos - u_neg + a >= -w_prev
        abs_neg = np.zeros((n, n_vars), dtype=np.float64)
        abs_neg[:, :n] = eye
        abs_neg[:, n : 2 * n] = -eye
        abs_neg[:, 2 * n :] = eye
        ineq_rows.append(abs_neg)
        ineq_rhs.append(-w_prev_arr)

        # sum(a) <= max_gross_leverage  <=>  -sum(a) >= -max_gross_leverage
        gross_row = np.zeros((1, n_vars), dtype=np.float64)
        gross_row[0, 2 * n :] = -1.0
        ineq_rows.append(gross_row)
        ineq_rhs.append(np.array([-float(max_gross_leverage)], dtype=np.float64))

    if net_exposure_bounds is not None:
        net_lo, net_hi = net_exposure_bounds
        prev_net = float(np.sum(w_prev_arr))
        row_lo = np.zeros((1, n_vars), dtype=np.float64)
        row_lo[0, :n] = 1.0
        row_lo[0, n : 2 * n] = -1.0
        ineq_rows.append(row_lo)
        ineq_rhs.append(np.array([net_lo - prev_net], dtype=np.float64))

        row_hi = -row_lo
        ineq_rows.append(row_hi)
        ineq_rhs.append(np.array([prev_net - net_hi], dtype=np.float64))

    a_ineq = np.vstack(ineq_rows)
    b_ineq = np.concatenate(ineq_rhs)

    constraints: list[dict[str, object]] = [
        {"type": "ineq", "fun": lambda x: a_ineq @ x - b_ineq, "jac": lambda x: a_ineq}
    ]

    if target_net_exposure is not None:
        prev_net = float(np.sum(w_prev_arr))
        a_eq = np.zeros((1, n_vars), dtype=np.float64)
        a_eq[0, :n] = 1.0
        a_eq[0, n : 2 * n] = -1.0
        b_eq = np.array([target_net_exposure - prev_net], dtype=np.float64)
        constraints.append(
            {"type": "eq", "fun": lambda x: a_eq @ x - b_eq, "jac": lambda x: a_eq}
        )

    obj_scale = max(
        float(gamma * np.trace(sigma) / float(n)),
        float(np.max(np.abs(mu_arr))),
        float(np.max(tc)),
        1e-8,
    )
    inv_scale = 1.0 / obj_scale

    def fun(x: np.ndarray) -> float:
        u_pos = x[:n]
        u_neg = x[n : 2 * n]
        w = w_prev_arr + u_pos - u_neg
        val = (
            0.5 * gamma * float(w @ sigma @ w)
            - float(np.dot(mu_arr, w))
            + float(np.dot(tc, u_pos + u_neg))
        )
        return val * inv_scale

    def jac(x: np.ndarray) -> np.ndarray:
        u_pos = x[:n]
        u_neg = x[n : 2 * n]
        w = w_prev_arr + u_pos - u_neg
        g_w = gamma * (sigma @ w) - mu_arr
        grad = np.zeros(n_vars, dtype=np.float64)
        grad[:n] = (g_w + tc) * inv_scale
        grad[n : 2 * n] = (-g_w + tc) * inv_scale
        return grad

    # Construct a feasible starting point near w_prev.
    w0 = np.clip(w_prev_arr, lower, upper)
    if max_gross_leverage is not None:
        gross0 = float(np.sum(np.abs(w0)))
        if gross0 > max_gross_leverage and gross0 > 0.0:
            w0 = w0 * (max_gross_leverage / gross0)
    dw0 = w0 - w_prev_arr
    if use_abs_aux:
        x0 = np.concatenate([np.maximum(dw0, 0.0), np.maximum(-dw0, 0.0), np.abs(w0)])
    else:
        x0 = np.concatenate([np.maximum(dw0, 0.0), np.maximum(-dw0, 0.0)])

    bounds = [(0.0, None)] * n_vars
    res = minimize(
        fun,
        x0,
        method="SLSQP",
        jac=jac,
        bounds=bounds,
        constraints=constraints,
        options={"ftol": tol, "maxiter": max_iter},
    )

    u_pos_opt = np.maximum(res.x[:n], 0.0)
    u_neg_opt = np.maximum(res.x[n : 2 * n], 0.0)
    trade = u_pos_opt - u_neg_opt
    w_opt = w_prev_arr + trade

    # Clean negligible solver jitter on inactive coordinates without sacrificing optimality.
    tiny = np.abs(trade) < 1e-11
    if np.any(tiny):
        candidate = w_opt.copy()
        candidate[tiny] = w_prev_arr[tiny]
        if (
            is_feasible(candidate, eps=1e-8)
            and eval_objective(candidate) >= eval_objective(w_opt) - 1e-12 * obj_scale
        ):
            w_opt = candidate
            trade = w_opt - w_prev_arr

    return AllocationResult(
        weights=w_opt,
        trade=trade,
        turnover=float(np.sum(np.abs(trade))),
        objective=eval_objective(w_opt),
        gross_leverage=float(np.sum(np.abs(w_opt))),
        net_exposure=float(np.sum(w_opt)),
        converged=bool(res.success),
        iterations=int(res.nit),
    )


def student_t_cvar(
    *,
    loc: float = 0.0,
    scale: float = 1.0,
    df: float = 5.0,
    alpha: float = 0.95,
    scale_is_std: bool = False,
) -> float:
    """Analytical Expected Shortfall (CVaR) of loss L = -R for Student-t returns.

    Returns E[-R | -R >= VaR_alpha] as a positive loss number for standard right-tail risk.
    When scale_is_std=True (requires df > 2), scale is interpreted as return standard deviation
    and mapped to the Student-t scale parameter via scale * sqrt((df - 2) / df).
    """
    if scale <= 0.0:
        raise ValueError(f"scale must be positive, got {scale}")
    if df <= 1.0:
        raise ValueError(f"df must be > 1 for finite expected shortfall, got {df}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    if scale_is_std:
        if df <= 2.0:
            raise ValueError(f"df must be > 2 when scale_is_std=True, got {df}")
        t_scale = scale * float(np.sqrt((df - 2.0) / df))
    else:
        t_scale = float(scale)

    q_alpha = float(student_t.ppf(alpha, df))
    pdf_q = float(student_t.pdf(q_alpha, df))
    tail_factor = (pdf_q / (1.0 - alpha)) * ((df + q_alpha * q_alpha) / (df - 1.0))
    return float(-loc + t_scale * tail_factor)


def empirical_cvar(returns: np.ndarray, *, alpha: float = 0.95) -> float:
    """Exact discrete Rockafellar-Uryasev Expected Shortfall (CVaR) of loss L = -returns."""
    arr = np.asarray(returns, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("returns must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("returns must contain only finite values")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    losses = np.sort(-arr)
    n = losses.size
    tail_mass = (1.0 - alpha) * n
    n_whole = int(np.floor(tail_mass))
    rem = tail_mass - n_whole

    total = float(np.sum(losses[n - n_whole :])) if n_whole > 0 else 0.0
    if rem > 0.0 and n_whole < n:
        total += rem * float(losses[n - n_whole - 1])
    return float(total / tail_mass)


def bayesian_mean_cov_update(
    prior_mean: np.ndarray,
    prior_cov: np.ndarray,
    observations: np.ndarray,
    *,
    prior_mean_strength: float,
    prior_cov_df: float | None = None,
) -> BayesianUpdateResult:
    """Conjugate Normal-Inverse-Wishart posterior update fusing prior stats with live OOS data.

    In 1D this reduces identically to the conjugate Normal-Inverse-Gamma update.
    The prior covariance parameter satisfies E[Sigma] = prior_cov under the prior.
    """
    mu0 = np.asarray(prior_mean, dtype=np.float64)
    cov0 = np.asarray(prior_cov, dtype=np.float64)
    obs = np.asarray(observations, dtype=np.float64)

    if mu0.ndim != 1 or mu0.size == 0:
        raise ValueError(f"prior_mean must be a non-empty 1D array, got shape {mu0.shape}")
    n = mu0.size
    if cov0.shape != (n, n):
        raise ValueError(f"prior_cov must have shape ({n}, {n}), got {cov0.shape}")
    if obs.ndim == 1 and n == 1:
        obs = obs.reshape(-1, 1)
    if obs.ndim != 2 or obs.shape[1] != n:
        raise ValueError(f"observations must have shape (T, {n}), got {obs.shape}")
    if not (np.all(np.isfinite(mu0)) and np.all(np.isfinite(cov0)) and np.all(np.isfinite(obs))):
        raise ValueError("prior_mean, prior_cov, and observations must contain only finite values")
    if prior_mean_strength <= 0.0:
        raise ValueError(f"prior_mean_strength must be positive, got {prior_mean_strength}")

    sym_cov0 = 0.5 * (cov0 + cov0.T)
    if float(np.linalg.eigvalsh(sym_cov0)[0]) <= 0.0:
        raise ValueError("prior_cov must be strictly positive definite")

    kappa0 = float(prior_mean_strength)
    nu0 = float(kappa0 + n + 1.0) if prior_cov_df is None else float(prior_cov_df)
    if nu0 <= n + 1.0:
        raise ValueError(f"prior_cov_df must be > N + 1 ({n + 1}), got {nu0}")

    t_obs = obs.shape[0]
    psi0 = (nu0 - n - 1.0) * sym_cov0
    kappa_n = kappa0 + float(t_obs)
    nu_n = nu0 + float(t_obs)

    if t_obs == 0:
        mu_n = mu0.copy()
        psi_n = psi0.copy()
    else:
        x_bar = np.mean(obs, axis=0)
        centered = obs - x_bar
        scatter = centered.T @ centered
        diff = x_bar - mu0
        mu_n = (kappa0 * mu0 + t_obs * x_bar) / kappa_n
        psi_n = psi0 + scatter + (kappa0 * t_obs / kappa_n) * np.outer(diff, diff)

    post_cov = psi_n / (nu_n - n - 1.0)
    post_cov = 0.5 * (post_cov + post_cov.T)
    pred_cov = ((kappa_n + 1.0) / kappa_n) * post_cov
    pred_df = nu_n - n + 1.0

    return BayesianUpdateResult(
        posterior_mean=mu_n,
        posterior_cov=post_cov,
        predictive_cov=pred_cov,
        predictive_df=pred_df,
        posterior_mean_strength=kappa_n,
        posterior_cov_df=nu_n,
    )
