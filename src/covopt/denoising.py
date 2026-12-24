from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import squareform

from covopt.projection import nearest_psd_matrix


@dataclass(frozen=True)
class RMTDenoiseResult:
    """Result of Marchenko-Pastur random-matrix covariance denoising."""

    covariance: np.ndarray
    correlation: np.ndarray
    sigma2: float
    lambda_minus: float
    lambda_plus: float
    q: float
    n_signals: int
    raw_eigenvalues: np.ndarray
    denoised_eigenvalues: np.ndarray


@dataclass(frozen=True)
class ShrinkageResult:
    """Result of Ledoit-Wolf analytical linear shrinkage."""

    covariance: np.ndarray
    shrinkage: float
    target: np.ndarray
    sample_covariance: np.ndarray


@dataclass(frozen=True)
class NCOResult:
    """Result of Nested Clustered Optimization (Lopez de Prado 2019)."""

    weights: np.ndarray
    cluster_labels: np.ndarray
    n_clusters: int
    intra_weights: np.ndarray
    inter_weights: np.ndarray
    reduced_covariance: np.ndarray


def _cov_to_corr(cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sym = 0.5 * (cov + cov.T)
    diag = np.diag(sym)
    if np.any(diag <= 0.0):
        raise ValueError("covariance matrix must have strictly positive diagonal entries")
    std = np.sqrt(diag)
    corr = sym / np.outer(std, std)
    corr = np.clip(0.5 * (corr + corr.T), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return corr, std


def marchenko_pastur_pdf(
    x: np.ndarray | float,
    sigma2: float,
    q: float,
) -> np.ndarray:
    """Continuous Marchenko-Pastur eigenvalue density for aspect ratio q = N / T.

    For q <= 1, the density integrates to 1 on [lambda_-, lambda_+].
    For q > 1, the continuous bulk integrates to 1 / q (with mass 1 - 1 / q at 0).
    """
    if sigma2 <= 0.0:
        raise ValueError(f"sigma2 must be positive, got {sigma2}")
    if q <= 0.0:
        raise ValueError(f"q must be positive, got {q}")

    arr = np.asarray(x, dtype=np.float64)
    sqrt_q = np.sqrt(q)
    lam_minus = sigma2 * (1.0 - sqrt_q) ** 2
    lam_plus = sigma2 * (1.0 + sqrt_q) ** 2

    pdf = np.zeros_like(arr, dtype=np.float64)
    mask = (arr > lam_minus) & (arr < lam_plus)
    if np.any(mask):
        xm = arr[mask]
        pdf[mask] = np.sqrt((lam_plus - xm) * (xm - lam_minus)) / (2.0 * np.pi * sigma2 * q * xm)
    return pdf


def _gaussian_kde_eval(samples: np.ndarray, grid: np.ndarray, bandwidth: float) -> np.ndarray:
    z = (grid[:, None] - samples[None, :]) / bandwidth
    density = np.mean(np.exp(-0.5 * z * z), axis=1) / (bandwidth * np.sqrt(2.0 * np.pi))
    return density


def _fit_mp_sigma2(
    eigvals: np.ndarray,
    q: float,
    kde_bandwidth: float | None = None,
) -> float:
    """Fit noise variance sigma^2 by minimizing integrated L2 distance to Marchenko-Pastur PDF."""
    if q > 1.0:
        fit_vals = eigvals[eigvals > 1e-10]
        if fit_vals.size < 2:
            return float(np.clip(np.mean(eigvals), 1e-4, 1.0))
        mass_scale = 1.0 / q
    else:
        fit_vals = eigvals
        mass_scale = 1.0

    if kde_bandwidth is None:
        q75, q25 = np.percentile(fit_vals, [75.0, 25.0])
        iqr_scale = (q75 - q25) / 1.349
        std_scale = float(np.std(fit_vals))
        robust_scale = min(std_scale, iqr_scale) if iqr_scale > 1e-8 else std_scale
        robust_scale = max(robust_scale, 1e-3)
        bw = 0.9 * robust_scale * (fit_vals.size ** (-0.2))
    else:
        if kde_bandwidth <= 0.0:
            raise ValueError(f"kde_bandwidth must be positive, got {kde_bandwidth}")
        bw = float(kde_bandwidth)

    upper_bound_grid = min(float(np.max(fit_vals)) + 3.0 * bw, 1.15 * (1.0 + np.sqrt(q)) ** 2)
    upper_bound_grid = max(upper_bound_grid, 1e-2)
    dx = upper_bound_grid / 1000.0
    grid = (np.arange(1000, dtype=np.float64) + 0.5) * dx
    emp_pdf = _gaussian_kde_eval(fit_vals, grid, bw) * mass_scale

    def loss(sigma2: float) -> float:
        mp_pdf = marchenko_pastur_pdf(grid, sigma2, q)
        diff = mp_pdf - emp_pdf
        return float(np.dot(diff, diff) * dx)

    coarse = np.linspace(0.02, 1.0, 120)
    coarse_losses = np.array([loss(float(s)) for s in coarse])
    best_idx = int(np.argmin(coarse_losses))
    lo = float(coarse[max(0, best_idx - 2)])
    hi = float(coarse[min(len(coarse) - 1, best_idx + 2)])
    res = minimize_scalar(loss, bounds=(lo, hi), method="bounded", options={"xatol": 1e-6})
    return float(np.clip(res.x, 1e-4, 1.0))


def rmt_denoise_covariance(
    cov: np.ndarray,
    *,
    n_obs: int | None = None,
    q: float | None = None,
    method: Literal["constant_residual", "targeted_shrinkage"] = "constant_residual",
    alpha: float = 0.0,
    kde_bandwidth: float | None = None,
    min_eig: float = 1e-8,
) -> RMTDenoiseResult:
    """Denoise a sample covariance matrix using the Marchenko-Pastur eigenvalue bulk edge."""
    arr = np.asarray(cov, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 2:
        raise ValueError(f"cov must be a square 2D array with N >= 2, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("cov must contain only finite values")

    n_assets = arr.shape[0]
    if n_obs is None and q is None:
        raise ValueError("Specify either n_obs or q = N / T")
    if q is None:
        if n_obs is None or n_obs <= 0:
            raise ValueError(f"n_obs must be positive, got {n_obs}")
        q_val = n_assets / float(n_obs)
    else:
        if q <= 0.0:
            raise ValueError(f"q must be positive, got {q}")
        q_val = float(q)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must lie in [0, 1], got {alpha}")

    corr, std = _cov_to_corr(arr)
    eigvals_asc, eigvecs_asc = np.linalg.eigh(corr)
    eigvals = np.maximum(eigvals_asc[::-1], 0.0)
    eigvecs = eigvecs_asc[:, ::-1]

    sigma2 = _fit_mp_sigma2(eigvals, q_val, kde_bandwidth=kde_bandwidth)
    sqrt_q = float(np.sqrt(q_val))
    lam_minus = sigma2 * (1.0 - sqrt_q) ** 2
    lam_plus = sigma2 * (1.0 + sqrt_q) ** 2

    signal_mask = eigvals > lam_plus
    n_signals = int(np.sum(signal_mask))

    if method == "constant_residual":
        denoised_eigs = eigvals.copy()
        if n_signals < n_assets:
            noise_mean = float(np.mean(denoised_eigs[n_signals:]))
            denoised_eigs[n_signals:] = max(noise_mean, min_eig)
        denoised_eigs = np.maximum(denoised_eigs, min_eig)
        corr_raw = (eigvecs * denoised_eigs) @ eigvecs.T
    elif method == "targeted_shrinkage":
        v_sig = eigvecs[:, :n_signals]
        e_sig = eigvals[:n_signals]
        v_noise = eigvecs[:, n_signals:]
        e_noise = eigvals[n_signals:]
        c_sig = (v_sig * e_sig) @ v_sig.T if n_signals > 0 else np.zeros_like(corr)
        c_noise = (v_noise * e_noise) @ v_noise.T if n_signals < n_assets else np.zeros_like(corr)
        c_noise_shrunk = alpha * c_noise + (1.0 - alpha) * np.diag(np.diag(c_noise))
        corr_raw = c_sig + c_noise_shrunk
    else:
        raise ValueError(f"Unknown denoising method: {method!r}")

    corr_raw = nearest_psd_matrix(corr_raw, min_eig=min_eig)
    raw_std = np.sqrt(np.diag(corr_raw))
    corr_denoised = corr_raw / np.outer(raw_std, raw_std)
    corr_denoised = np.clip(0.5 * (corr_denoised + corr_denoised.T), -1.0, 1.0)
    np.fill_diagonal(corr_denoised, 1.0)

    cov_denoised = corr_denoised * np.outer(std, std)
    cov_denoised = 0.5 * (cov_denoised + cov_denoised.T)
    final_eigs = np.linalg.eigvalsh(corr_denoised)[::-1]

    return RMTDenoiseResult(
        covariance=cov_denoised,
        correlation=corr_denoised,
        sigma2=sigma2,
        lambda_minus=lam_minus,
        lambda_plus=lam_plus,
        q=q_val,
        n_signals=n_signals,
        raw_eigenvalues=eigvals,
        denoised_eigenvalues=final_eigs,
    )


def ledoit_wolf_shrinkage(
    returns: np.ndarray,
    *,
    target: Literal["identity", "constant_correlation"] = "identity",
    demean: bool = True,
) -> ShrinkageResult:
    """Exact closed-form Ledoit-Wolf (2004) analytical linear covariance shrinkage."""
    x = np.asarray(returns, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 1:
        raise ValueError(f"returns must be a 2D array with T >= 2 and N >= 1, got {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("returns must contain only finite values")

    t_obs, n_assets = x.shape
    xc = x - np.mean(x, axis=0, keepdims=True) if demean else x.copy()
    sample = (xc.T @ xc) / float(t_obs)
    sample = 0.5 * (sample + sample.T)

    if target == "identity":
        mu = float(np.trace(sample)) / float(n_assets)
        target_mat = mu * np.eye(n_assets, dtype=np.float64)
        diff = sample - target_mat
        d2 = float(np.sum(diff * diff)) / float(n_assets)
        if d2 <= 0.0:
            shrinkage = 0.0
        else:
            row_sq_norms = np.sum(xc * xc, axis=1)
            sample_frob2 = float(np.sum(sample * sample))
            b2_bar = (float(np.mean(row_sq_norms * row_sq_norms)) - sample_frob2) / float(
                t_obs * n_assets
            )
            b2 = min(max(b2_bar, 0.0), d2)
            shrinkage = float(np.clip(b2 / d2, 0.0, 1.0))
    elif target == "constant_correlation":
        var = np.diag(sample)
        std = np.sqrt(np.maximum(var, 0.0))
        safe_std = np.where(std > 0.0, std, 1.0)
        if n_assets == 1:
            r_bar = 0.0
            target_mat = sample.copy()
        else:
            corr = sample / np.outer(safe_std, safe_std)
            corr = np.where(np.outer(std > 0.0, std > 0.0), corr, 0.0)
            np.fill_diagonal(corr, 0.0)
            r_bar = float(np.sum(corr)) / float(n_assets * (n_assets - 1))
            target_mat = r_bar * np.outer(std, std)
            np.fill_diagonal(target_mat, var)

        xc2 = xc * xc
        pi_mat = (xc2.T @ xc2) / float(t_obs) - sample * sample
        pi_hat = float(np.sum(pi_mat))

        rho_diag = float(np.trace(pi_mat))
        theta_ii_ij = ((xc2 * xc).T @ xc) / float(t_obs) - var[:, None] * sample
        ratio = np.where(std[:, None] > 0.0, std[None, :] / safe_std[:, None], 0.0)
        weighted = ratio * theta_ii_ij
        np.fill_diagonal(weighted, 0.0)
        rho_off = r_bar * float(np.sum(weighted))
        rho_hat = rho_diag + rho_off

        gamma_hat = float(np.sum((target_mat - sample) ** 2))
        if gamma_hat <= 0.0:
            shrinkage = 0.0
        else:
            kappa = (pi_hat - rho_hat) / gamma_hat
            shrinkage = float(np.clip(kappa / float(t_obs), 0.0, 1.0))
    else:
        raise ValueError(f"Unknown shrinkage target: {target!r}")

    shrunk = shrinkage * target_mat + (1.0 - shrinkage) * sample
    shrunk = 0.5 * (shrunk + shrunk.T)
    return ShrinkageResult(
        covariance=shrunk,
        shrinkage=shrinkage,
        target=target_mat,
        sample_covariance=sample,
    )


def _mean_silhouette_score(dist: np.ndarray, labels: np.ndarray) -> float:
    n = dist.shape[0]
    unique_labels = np.unique(labels)
    if unique_labels.size < 2 or unique_labels.size >= n:
        return -1.0

    scores = np.zeros(n, dtype=np.float64)
    members = {int(lbl): np.flatnonzero(labels == lbl) for lbl in unique_labels}
    for i in range(n):
        c = int(labels[i])
        same = members[c]
        if same.size <= 1:
            scores[i] = 0.0
            continue
        a_i = float(np.sum(dist[i, same])) / float(same.size - 1)
        b_i = min(
            float(np.mean(dist[i, idx]))
            for other, idx in members.items()
            if other != c
        )
        denom = max(a_i, b_i)
        scores[i] = (b_i - a_i) / denom if denom > 0.0 else 0.0
    return float(np.mean(scores))


def _solve_unconstrained_weights(
    cov: np.ndarray,
    mu: np.ndarray | None,
    min_eig: float,
) -> np.ndarray:
    n = cov.shape[0]
    if n == 1:
        return np.ones(1, dtype=np.float64)

    reg_cov = nearest_psd_matrix(cov, min_eig=min_eig)
    ones = np.ones(n, dtype=np.float64)
    if mu is not None:
        raw = np.linalg.solve(reg_cov, mu)
        total = float(np.sum(raw))
        if total > 1e-10:
            return raw / total
    raw = np.linalg.solve(reg_cov, ones)
    return raw / float(np.sum(raw))


def nco_weights(
    cov: np.ndarray,
    mu: np.ndarray | None = None,
    *,
    n_clusters: int | None = None,
    max_clusters: int | None = None,
    linkage_method: str = "ward",
    min_eig: float = 1e-8,
) -> NCOResult:
    """Nested Clustered Optimization (Lopez de Prado 2019).

    Clusters assets via correlation distance, solves intra-cluster minimum-variance or
    max-Sharpe portfolios, and combines clusters on the reduced covariance matrix.
    """
    arr = np.asarray(cov, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 1:
        raise ValueError(f"cov must be a non-empty square 2D array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("cov must contain only finite values")

    n = arr.shape[0]
    mu_arr: np.ndarray | None = None
    if mu is not None:
        mu_arr = np.asarray(mu, dtype=np.float64)
        if mu_arr.shape != (n,):
            raise ValueError(f"mu must have shape ({n},), got {mu_arr.shape}")
        if not np.all(np.isfinite(mu_arr)):
            raise ValueError("mu must contain only finite values")

    sym_cov = 0.5 * (arr + arr.T)
    if n <= 2:
        w = _solve_unconstrained_weights(sym_cov, mu_arr, min_eig)
        intra = w.reshape(n, 1)
        reduced = intra.T @ sym_cov @ intra
        return NCOResult(
            weights=w,
            cluster_labels=np.zeros(n, dtype=np.int64),
            n_clusters=1,
            intra_weights=intra,
            inter_weights=np.ones(1, dtype=np.float64),
            reduced_covariance=reduced,
        )

    corr, _ = _cov_to_corr(sym_cov)
    dist = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, 1.0))
    np.fill_diagonal(dist, 0.0)
    z_link = linkage(squareform(dist, checks=False), method=linkage_method)

    if n_clusters is not None:
        if not 1 <= n_clusters <= n:
            raise ValueError(f"n_clusters must be in [1, {n}], got {n_clusters}")
        best_labels = fcluster(z_link, t=n_clusters, criterion="maxclust") - 1
    else:
        upper_k = min(max_clusters if max_clusters is not None else max(2, n // 2), n - 1)
        best_score = -np.inf
        best_labels = np.zeros(n, dtype=np.int64)
        for k in range(2, upper_k + 1):
            candidate = fcluster(z_link, t=k, criterion="maxclust") - 1
            if np.unique(candidate).size < 2:
                continue
            score = _mean_silhouette_score(dist, candidate)
            if score > best_score:
                best_score = score
                best_labels = candidate

    unique_clusters = np.unique(best_labels)
    remap = {int(old): idx for idx, old in enumerate(unique_clusters)}
    labels = np.array([remap[int(lbl)] for lbl in best_labels], dtype=np.int64)
    k_eff = unique_clusters.size

    intra = np.zeros((n, k_eff), dtype=np.float64)
    for c in range(k_eff):
        idx = np.flatnonzero(labels == c)
        sub_cov = sym_cov[np.ix_(idx, idx)]
        sub_mu = mu_arr[idx] if mu_arr is not None else None
        intra[idx, c] = _solve_unconstrained_weights(sub_cov, sub_mu, min_eig)

    reduced_cov = 0.5 * (intra.T @ sym_cov @ intra + (intra.T @ sym_cov @ intra).T)
    reduced_mu = intra.T @ mu_arr if mu_arr is not None else None
    inter = _solve_unconstrained_weights(reduced_cov, reduced_mu, min_eig)
    weights = intra @ inter

    return NCOResult(
        weights=weights,
        cluster_labels=labels,
        n_clusters=k_eff,
        intra_weights=intra,
        inter_weights=inter,
        reduced_covariance=reduced_cov,
    )
