from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ProjectionResult:
    """Result of Frobenius-norm correlation matrix projection."""

    matrix: np.ndarray
    frobenius_distance: float
    iterations: int
    converged: bool
    min_eigenvalue: float


def _validate_square_matrix(matrix: np.ndarray, name: str = "matrix") -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] == 0:
        raise ValueError(f"{name} must be a non-empty square 2D array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def nearest_psd_matrix(matrix: np.ndarray, min_eig: float = 1e-8) -> np.ndarray:
    """Exact Frobenius-norm projection onto symmetric matrices with eigenvalues >= min_eig."""
    arr = _validate_square_matrix(matrix)
    sym = 0.5 * (arr + arr.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    clipped = np.maximum(eigvals, float(min_eig))
    projected = (eigvecs * clipped) @ eigvecs.T
    return 0.5 * (projected + projected.T)


def nearest_correlation_matrix(
    matrix: np.ndarray,
    *,
    min_eig: float = 0.0,
    tol: float = 1e-10,
    max_iter: int = 500,
) -> ProjectionResult:
    """Higham (2002) alternating projections with Dykstra correction.

    Finds the unique symmetric correlation matrix (unit diagonal, eigenvalues >= min_eig)
    minimizing ||X - matrix||_F.
    """
    arr = _validate_square_matrix(matrix)
    n = arr.shape[0]
    if min_eig > 1.0:
        raise ValueError(f"min_eig must be <= 1.0 for a unit-diagonal matrix, got {min_eig}")
    if tol <= 0.0:
        raise ValueError(f"tol must be positive, got {tol}")
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")

    if n == 1:
        res = np.ones((1, 1), dtype=np.float64)
        return ProjectionResult(
            matrix=res,
            frobenius_distance=float(np.linalg.norm(res - arr, ord="fro")),
            iterations=0,
            converged=True,
            min_eigenvalue=1.0,
        )

    y = 0.5 * (arr + arr.T)
    delta_s = np.zeros_like(y)
    converged = False
    iterations = 0

    for k in range(1, max_iter + 1):
        iterations = k
        r = y - delta_s
        x = nearest_psd_matrix(r, min_eig=min_eig)
        delta_s = x - r

        y_next = x.copy()
        np.fill_diagonal(y_next, 1.0)
        y_next = 0.5 * (y_next + y_next.T)

        scale = max(float(np.linalg.norm(y_next, ord="fro")), 1.0)
        diff_xy = float(np.linalg.norm(y_next - x, ord="fro")) / scale
        diff_yy = float(np.linalg.norm(y_next - y, ord="fro")) / scale
        y = y_next

        if max(diff_xy, diff_yy) <= tol:
            converged = True
            break

    # Guarantee exact unit diagonal and min_eig feasibility via minimal shrinkage toward I.
    lam_min = float(np.linalg.eigvalsh(y)[0])
    if lam_min < min_eig:
        if min_eig >= 1.0:
            y = np.eye(n, dtype=np.float64)
        else:
            alpha = (min_eig - lam_min) / (1.0 - lam_min)
            alpha = min(1.0, max(0.0, alpha + 1e-15))
            y = (1.0 - alpha) * y + alpha * np.eye(n, dtype=np.float64)
            np.fill_diagonal(y, 1.0)
            y = 0.5 * (y + y.T)
        lam_min = float(np.linalg.eigvalsh(y)[0])

    dist = float(np.linalg.norm(y - arr, ord="fro"))
    return ProjectionResult(
        matrix=y,
        frobenius_distance=dist,
        iterations=iterations,
        converged=converged,
        min_eigenvalue=lam_min,
    )
