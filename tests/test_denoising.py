from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad

from covopt.denoising import (
    ledoit_wolf_shrinkage,
    marchenko_pastur_pdf,
    nco_weights,
    rmt_denoise_covariance,
)


def _make_factor_covariance(
    rng: np.random.Generator,
    n_assets: int,
    n_factors: int,
    factor_strength: float = 0.65,
) -> np.ndarray:
    loadings = rng.standard_normal((n_assets, n_factors))
    q_mat, _ = np.linalg.qr(loadings)
    factor_vars = np.linspace(1.8, 0.8, n_factors) * (n_assets * factor_strength / n_factors)
    signal = (q_mat * factor_vars) @ q_mat.T
    idio_var = rng.uniform(0.6, 1.4, size=n_assets)
    cov = signal + np.diag(idio_var)
    vol_scale = rng.uniform(0.12, 0.30, size=n_assets)
    d = np.sqrt(np.diag(cov))
    corr = cov / np.outer(d, d)
    cov_scaled = corr * np.outer(vol_scale, vol_scale)
    return 0.5 * (cov_scaled + cov_scaled.T)


def _make_block_covariance(
    n_blocks: int,
    block_size: int,
    intra_corr: float = 0.65,
    inter_corr: float = 0.05,
    vol: float = 0.20,
) -> np.ndarray:
    n = n_blocks * block_size
    corr = np.full((n, n), inter_corr, dtype=np.float64)
    for b in range(n_blocks):
        s = b * block_size
        e = s + block_size
        corr[s:e, s:e] = intra_corr
    np.fill_diagonal(corr, 1.0)
    return (vol * vol) * corr


def _min_var_weights(cov: np.ndarray) -> np.ndarray:
    reg = 0.5 * (cov + cov.T)
    min_e = float(np.linalg.eigvalsh(reg)[0])
    if min_e < 1e-8:
        reg = reg + (1e-8 - min_e) * np.eye(reg.shape[0])
    w = np.linalg.solve(reg, np.ones(reg.shape[0]))
    return w / float(np.sum(w))


def test_marchenko_pastur_pdf_mass() -> None:
    for sigma2, q in [(1.0, 0.25), (0.6, 0.5), (0.8, 1.0), (0.7, 1.6)]:
        lam_min = sigma2 * (1.0 - np.sqrt(q)) ** 2
        lam_max = sigma2 * (1.0 + np.sqrt(q)) ** 2
        mass, _ = quad(
            lambda v, s2=sigma2, qv=q: float(marchenko_pastur_pdf(v, s2, qv)),
            lam_min,
            lam_max,
            limit=200,
        )
        expected = 1.0 if q <= 1.0 else 1.0 / q
        assert np.isclose(mass, expected, rtol=1e-4)


def test_rmt_separates_true_factor_spikes_and_preserves_trace() -> None:
    rng = np.random.default_rng(11)
    n, t_obs, k_true = 80, 240, 5
    true_cov = _make_factor_covariance(rng, n, k_true, factor_strength=0.65)
    returns = rng.multivariate_normal(np.zeros(n), true_cov, size=t_obs)
    sample_cov = np.cov(returns, rowvar=False, ddof=1)

    res = rmt_denoise_covariance(sample_cov, n_obs=t_obs)
    assert res.n_signals == k_true
    assert np.isclose(np.trace(res.covariance), np.trace(sample_cov), rtol=1e-10)
    assert np.allclose(np.diag(res.correlation), 1.0, atol=1e-12)
    assert np.allclose(res.covariance, res.covariance.T, atol=1e-12)
    assert float(np.linalg.eigvalsh(res.covariance)[0]) > float(np.linalg.eigvalsh(sample_cov)[0])
    assert res.raw_eigenvalues[k_true - 1] > res.lambda_plus > res.raw_eigenvalues[k_true]


def test_rmt_handles_singular_high_dimensional_regime_and_targeted_shrinkage() -> None:
    rng = np.random.default_rng(22)
    n, t_obs, k_true = 80, 60, 3
    true_cov = _make_factor_covariance(rng, n, k_true, factor_strength=0.70)
    returns = rng.multivariate_normal(np.zeros(n), true_cov, size=t_obs)
    sample_cov = np.cov(returns, rowvar=False, ddof=1)
    assert float(np.linalg.eigvalsh(sample_cov)[0]) < 1e-10

    res = rmt_denoise_covariance(sample_cov, n_obs=t_obs, method="constant_residual")
    assert res.n_signals == k_true
    assert float(np.linalg.eigvalsh(res.covariance)[0]) > 1e-4

    res_ts = rmt_denoise_covariance(sample_cov, n_obs=t_obs, method="targeted_shrinkage", alpha=0.0)
    assert res_ts.n_signals == k_true
    assert float(np.linalg.eigvalsh(res_ts.covariance)[0]) > 1e-4


def test_ledoit_wolf_matches_textbook_explicit_formulas() -> None:
    rng = np.random.default_rng(33)
    t_obs, n = 45, 10
    x = rng.standard_normal((t_obs, n))
    xc = x - x.mean(axis=0, keepdims=True)
    s = (xc.T @ xc) / t_obs

    # Explicit textbook identity target shrinkage.
    m = np.trace(s) / n
    d2 = np.sum((s - m * np.eye(n)) ** 2) / n
    b2_bar = sum(np.sum((np.outer(xc[t], xc[t]) - s) ** 2) for t in range(t_obs)) / (t_obs**2 * n)
    expected_id = min(b2_bar, d2) / d2
    res_id = ledoit_wolf_shrinkage(x, target="identity")
    assert np.isclose(res_id.shrinkage, expected_id, atol=1e-12)

    # Explicit textbook constant-correlation target shrinkage (Ledoit & Wolf 2004 JPM).
    std = np.sqrt(np.diag(s))
    r_bar = np.mean([s[i, j] / (std[i] * std[j]) for i in range(n) for j in range(n) if i != j])
    f = r_bar * np.outer(std, std)
    np.fill_diagonal(f, np.diag(s))
    pi_hat = 0.0
    rho_hat = 0.0
    for i in range(n):
        for j in range(n):
            pi_ij = np.mean((xc[:, i] * xc[:, j] - s[i, j]) ** 2)
            pi_hat += pi_ij
            if i == j:
                rho_hat += pi_ij
            else:
                th_ii = np.mean((xc[:, i] ** 2 - s[i, i]) * (xc[:, i] * xc[:, j] - s[i, j]))
                th_jj = np.mean((xc[:, j] ** 2 - s[j, j]) * (xc[:, i] * xc[:, j] - s[i, j]))
                rho_hat += 0.5 * r_bar * (
                    (std[j] / std[i]) * th_ii + (std[i] / std[j]) * th_jj
                )
    gamma_hat = np.sum((f - s) ** 2)
    expected_cc = float(np.clip((pi_hat - rho_hat) / (gamma_hat * t_obs), 0.0, 1.0))
    res_cc = ledoit_wolf_shrinkage(x, target="constant_correlation")
    assert np.isclose(res_cc.shrinkage, expected_cc, atol=1e-12)
    assert np.allclose(res_cc.target, f, atol=1e-12)


def test_rmt_and_ledoit_wolf_beat_sample_cov_in_high_nt_regime() -> None:
    rng = np.random.default_rng(44)
    n, t_obs, n_trials = 50, 90, 40
    true_cov = _make_factor_covariance(rng, n, n_factors=5, factor_strength=0.60)

    frob = {"sample": [], "lw_id": [], "lw_cc": [], "rmt": []}
    oos_vol = {"sample": [], "lw_id": [], "lw_cc": [], "rmt": []}

    for _ in range(n_trials):
        rets = rng.multivariate_normal(np.zeros(n), true_cov, size=t_obs)
        s_cov = np.cov(rets, rowvar=False, ddof=1)
        lw_id = ledoit_wolf_shrinkage(rets, target="identity").covariance
        lw_cc = ledoit_wolf_shrinkage(rets, target="constant_correlation").covariance
        rmt = rmt_denoise_covariance(s_cov, n_obs=t_obs).covariance

        for name, est in [("sample", s_cov), ("lw_id", lw_id), ("lw_cc", lw_cc), ("rmt", rmt)]:
            frob[name].append(float(np.linalg.norm(est - true_cov, ord="fro")))
            w = _min_var_weights(est)
            oos_vol[name].append(float(np.sqrt(w @ true_cov @ w)))

    for name in ("lw_id", "lw_cc", "rmt"):
        assert np.mean(frob[name]) < np.mean(frob["sample"])
        assert np.mean(oos_vol[name]) < np.mean(oos_vol["sample"])


def test_nco_reduces_weight_instability_and_oos_vol_vs_markowitz() -> None:
    rng = np.random.default_rng(55)
    true_cov = _make_block_covariance(n_blocks=5, block_size=8, intra_corr=0.65, inter_corr=0.05)
    n = true_cov.shape[0]
    t_obs = 80

    # On true covariance, auto-silhouette should recover the 5 blocks cleanly.
    true_nco = nco_weights(true_cov)
    assert true_nco.n_clusters == 5
    assert np.isclose(np.sum(true_nco.weights), 1.0, atol=1e-12)

    w_mv_list = []
    w_nco_list = []
    vol_mv = []
    vol_nco = []
    for _ in range(40):
        rets = rng.multivariate_normal(np.zeros(n), true_cov, size=t_obs)
        s_cov = np.cov(rets, rowvar=False, ddof=1)
        w_mv = _min_var_weights(s_cov)
        w_nco = nco_weights(s_cov, n_clusters=5).weights
        w_mv_list.append(w_mv)
        w_nco_list.append(w_nco)
        vol_mv.append(float(np.sqrt(w_mv @ true_cov @ w_mv)))
        vol_nco.append(float(np.sqrt(w_nco @ true_cov @ w_nco)))

    w_mv_arr = np.vstack(w_mv_list)
    w_nco_arr = np.vstack(w_nco_list)
    instability_mv = float(np.mean(np.linalg.norm(w_mv_arr - w_mv_arr.mean(axis=0), axis=1)))
    instability_nco = float(np.mean(np.linalg.norm(w_nco_arr - w_nco_arr.mean(axis=0), axis=1)))

    assert instability_nco < 0.7 * instability_mv
    assert float(np.mean(vol_nco)) < float(np.mean(vol_mv))


def test_denoising_validation_errors() -> None:
    with pytest.raises(ValueError):
        rmt_denoise_covariance(np.eye(5))
    with pytest.raises(ValueError):
        ledoit_wolf_shrinkage(np.ones((1, 5)))
    with pytest.raises(ValueError):
        nco_weights(np.eye(4), n_clusters=10)
