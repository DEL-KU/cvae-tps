"""Fit positive polynomial curves and measure source representation errors."""

import numpy as np
from scipy.optimize import lsq_linear

from .equations import bernstein_basis


def fit_bernstein(temperature, values, temperature_range, *, degree, relative_error=False):
    """Fit a specified polynomial degree with nonnegative Bernstein coefficients."""
    matrix = bernstein_basis(temperature, temperature_range, degree)
    y = np.asarray(values, float)
    if (matrix.ndim != 2 or y.shape != (len(matrix),)
            or not np.isfinite(y).all() or np.any(y <= 0)):
        raise ValueError("Expected positive finite property values, one per temperature")
    if np.linalg.matrix_rank(matrix) != degree+1:
        raise ValueError(f"At least {degree+1} distinct temperatures are needed to identify the polynomial")
    if relative_error:
        matrix, y = matrix/y[:, None], np.ones_like(y)
    result = lsq_linear(matrix, y, bounds=(0, np.inf), tol=1e-12)
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def errors(predicted, observed):
    """RMSE in input property units and relative errors for positive observations."""
    observed = np.asarray(observed)
    residual = np.asarray(predicted) - observed
    return {
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "relative_rmse_percent": float(100*np.sqrt(np.mean((residual/observed)**2))),
        "max_absolute_relative_error_percent": float(100*np.max(np.abs(residual/observed))),
    }
