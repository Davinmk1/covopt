from __future__ import annotations

import numpy as np
import pytest

from covopt.projection import nearest_correlation_matrix, nearest_psd_matrix


def _random_valid_correlation(
    rng: np.random.Generator, n: int, rank: int | None = None
) -> np.ndarray:
    k = n if rank is None else rank
    a = rng.standard_normal((n, k))
    cov = a @ a.T
    if rank is None:
        cov += 0.25 * np.eye(n)
    std = np.sqrt(np.diag(cov))
    corr = cov / np.outer(std, std)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    return corr


def _naive_clip_and_rescale(matrix: np.ndarray, min_eig: float = 1e-8) -> np.ndarray:
    psd = nearest_psd_matrix(matrix, min_eig=min_eig)
    std = np.sqrt(np.diag(psd))
    corr = psd / np.outer(std, std)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    return corr


def test_nearest_psd_matrix_spectral_projection_and_optimality() -> None:
    rng = np.random.default_rng(101)
    a = rng.standard_normal((15, 15))
    sym = 0.5 * (a + a.T)

    eps = 1e-6
    proj = nearest_psd_matrix(sym, min_eig=eps)

    assert np.allclose(proj, proj.T, atol=1e-14)
    assert float(np.linalg.eigvalsh(proj)[0]) >= eps - 1e-13

    # Exact Frobenius optimality: variational inequality <proj - sym, z - proj> >= 0 for PSD z.
    for _ in range(50):
        b = rng.standard_normal((15, 15))
        z = b @ b.T + eps * np.eye(15)
        inner = float(np.sum((proj - sym) * (z - proj)))
        assert inner >= -1e-9


def test_higham_converges_on_indefinite_perturbed_matrices() -> None:
    # Classic Higham (2002) 3x3 indefinite example.
    classic = np.array(
        [
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    assert float(np.linalg.eigvalsh(classic)[0]) < 0.0

    res = nearest_correlation_matrix(classic)
    assert res.converged
    assert np.allclose(res.matrix, res.matrix.T, atol=1e-12)
    assert np.allclose(np.diag(res.matrix), 1.0, atol=1e-8)
    assert float(np.linalg.eigvalsh(res.matrix)[0]) >= 0.0
    assert np.isclose(res.frobenius_distance, np.linalg.norm(res.matrix - classic, ord="fro"))

    # Higher-dimensional corrupted correlation matrices with min_eig=0.0 and min_eig=1e-6.
    rng = np.random.default_rng(202)
    for min_eig in (0.0, 1e-6):
        base = _random_valid_correlation(rng, 25)
        noise = rng.normal(0.0, 0.35, size=(25, 25))
        corrupted = base + 0.5 * (noise + noise.T)
        np.fill_diagonal(corrupted, 1.0)
        assert float(np.linalg.eigvalsh(corrupted)[0]) < -0.5

        out = nearest_correlation_matrix(corrupted, min_eig=min_eig)
        assert out.converged
        assert np.allclose(out.matrix, out.matrix.T, atol=1e-12)
        assert np.allclose(np.diag(out.matrix), 1.0, atol=1e-8)
        assert float(np.linalg.eigvalsh(out.matrix)[0]) >= min_eig - 1e-14
        assert out.iterations >= 1


def test_higham_idempotent_on_valid_correlation_matrices() -> None:
    rng = np.random.default_rng(303)
    pd_corr = _random_valid_correlation(rng, 20)
    res_pd = nearest_correlation_matrix(pd_corr)
    assert res_pd.converged
    assert np.allclose(res_pd.matrix, pd_corr, atol=1e-10)
    assert res_pd.frobenius_distance < 1e-10

    # Rank-deficient PSD correlation matrix (exact zero eigenvalues).
    psd_corr = _random_valid_correlation(rng, 15, rank=5)
    assert abs(float(np.linalg.eigvalsh(psd_corr)[0])) < 1e-12
    res_psd = nearest_correlation_matrix(psd_corr, min_eig=0.0)
    assert res_psd.converged
    assert np.allclose(res_psd.matrix, psd_corr, atol=1e-9)
    assert res_psd.frobenius_distance < 1e-9


def test_higham_strictly_beats_naive_clip_and_rescale_and_satisfies_kkt() -> None:
    rng = np.random.default_rng(404)
    for _ in range(20):
        base = _random_valid_correlation(rng, 20)
        pert = rng.normal(0.0, 0.3, size=(20, 20))
        indef = base + 0.5 * (pert + pert.T)
        np.fill_diagonal(indef, 1.0)
        if float(np.linalg.eigvalsh(indef)[0]) >= -0.1:
            indef[0, 1] = indef[1, 0] = 0.99
            indef[1, 2] = indef[2, 1] = 0.99
            indef[0, 2] = indef[2, 0] = -0.99

        higham = nearest_correlation_matrix(indef, min_eig=1e-8, tol=1e-11)
        naive = _naive_clip_and_rescale(indef, min_eig=1e-8)
        dist_naive = float(np.linalg.norm(naive - indef, ord="fro"))
        assert higham.frobenius_distance < dist_naive

    # Verify global convex projection variational inequality <Y - A, Z - Y> >= 0.
    a = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]], dtype=np.float64)
    y = nearest_correlation_matrix(a, min_eig=0.0, tol=1e-12).matrix
    for _ in range(200):
        z = _random_valid_correlation(rng, 3)
        assert float(np.sum((y - a) * (z - y))) >= -1e-7


def test_projection_validation_errors() -> None:
    with pytest.raises(ValueError):
        nearest_psd_matrix(np.ones((2, 3)))
    with pytest.raises(ValueError):
        nearest_correlation_matrix(np.eye(3), min_eig=1.5)
    with pytest.raises(ValueError):
        nearest_correlation_matrix(np.array([[1.0, np.nan], [np.nan, 1.0]]))
