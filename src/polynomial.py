from __future__ import annotations

import numpy as np


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def fit_relu_power_polynomial(
    degree: int,
    interval: tuple[float, float],
    n_grid: int | None = None,
    *,
    num_samples: int = 20001,
    method: str = "uniform_ls",
) -> np.ndarray:
    """Fit ReLU on an interval and return power-basis coefficients in ascending order.

    Coefficients are ordered as ``[c0, c1, c2, ...]`` so that
    ``P(x) = c0 + c1*x + c2*x**2 + ...``. The positional ``n_grid`` argument is
    kept for backward compatibility with older callers.
    """
    if degree < 0:
        raise ValueError("degree must be non-negative")
    if method != "uniform_ls":
        raise ValueError(f"unsupported ReLU polynomial fit method: {method!r}")
    lo, hi = interval
    if not lo < hi:
        raise ValueError(f"interval must satisfy lo < hi, got {interval}")
    samples = int(num_samples if n_grid is None else n_grid)
    if samples < degree + 1:
        raise ValueError(f"num_samples must be at least degree + 1, got {samples}")
    xs = np.linspace(lo, hi, samples, dtype=np.float64)
    ys = relu(xs)
    return np.polynomial.polynomial.polyfit(xs, ys, degree).astype(np.float64)


def fit_relu_quadratic_symmetric(radius: float) -> np.ndarray:
    """Return the continuous uniform-LS quadratic ReLU fit on [-R, R].

    Coefficients are power-basis coefficients in ascending order:
    ``[3R/32, 1/2, 15/(32R)]``.
    """
    radius = float(radius)
    if radius <= 0.0:
        raise ValueError("radius must be positive")
    return np.array([3.0 * radius / 32.0, 0.5, 15.0 / (32.0 * radius)], dtype=np.float64)


def fit_relu_sparse_even_power_polynomial(
    radius: float,
    *,
    even_powers: tuple[int, ...] = (0, 2, 4, 8),
    fix_linear_half: bool = True,
    num_samples: int = 20001,
) -> np.ndarray:
    """Fit a sparse ReLU polynomial on [-R, R] in ascending power-basis order.

    With ``fix_linear_half=True``, the odd component is fixed as ``0.5*x`` and
    the even component ``0.5*abs(x)`` is fit using the requested even powers.
    The returned dense coefficient vector is ordered as ``[c0, c1, ...]``.
    """
    radius = float(radius)
    if radius <= 0.0:
        raise ValueError("radius must be positive")
    if not even_powers:
        raise ValueError("even_powers must not be empty")
    if any(power < 0 or power % 2 != 0 for power in even_powers):
        raise ValueError(f"even_powers must contain non-negative even powers, got {even_powers}")
    degree = max(max(even_powers), 1 if fix_linear_half else 0)
    xs = np.linspace(-radius, radius, int(num_samples), dtype=np.float64)
    target = relu(xs) - (0.5 * xs if fix_linear_half else 0.0)
    design = np.stack([xs**power for power in even_powers], axis=1)
    fitted, *_ = np.linalg.lstsq(design, target, rcond=None)
    coeffs = np.zeros(degree + 1, dtype=np.float64)
    for power, coeff in zip(even_powers, fitted):
        coeffs[power] = coeff
    if fix_linear_half:
        coeffs[1] = 0.5
    return coeffs


def trim_high_degree(coeffs: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Trim trailing high-degree coefficients whose absolute value is below tol.

    Input and output coefficients are power-basis coefficients in ascending
    order. At least the constant term is retained.
    """
    values = np.asarray(coeffs, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(f"coeffs must be one-dimensional, got shape {values.shape}")
    last = len(values) - 1
    while last > 0 and abs(float(values[last])) < tol:
        last -= 1
    return values[: last + 1].copy()


def polynomial_degree(coeffs: np.ndarray, tol: float = 1e-10) -> int:
    """Return the effective degree for ascending power-basis coefficients."""
    return int(len(trim_high_degree(coeffs, tol=tol)) - 1)


def eval_power_polynomial(x: np.ndarray | float, coeffs: np.ndarray) -> np.ndarray | np.float64:
    """Evaluate ascending power-basis coefficients with Horner's method.

    ``coeffs`` must be ordered as ``[c0, c1, c2, ...]``.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x_arr, dtype=np.float64)
    for c in np.asarray(coeffs, dtype=np.float64)[::-1]:
        out = out * x_arr + c
    return out


def make_relu_power_polynomial(
    kind: str,
    radius: float,
    *,
    degree: int = 3,
    trim_tol: float = 1e-10,
    num_samples: int = 20001,
    empirical_samples: np.ndarray | None = None,
) -> np.ndarray:
    """Build a ReLU polynomial in ascending power-basis order for CLI callers."""
    if kind == "current_degree3":
        return fit_relu_power_polynomial(degree, (-radius, radius), num_samples=num_samples)
    if kind == "trimmed_degree3":
        coeffs = fit_relu_power_polynomial(degree, (-radius, radius), num_samples=num_samples)
        return trim_high_degree(coeffs, tol=trim_tol)
    if kind == "quadratic_ls":
        return fit_relu_power_polynomial(2, (-radius, radius), num_samples=num_samples)
    if kind == "quadratic_closed_form":
        return fit_relu_quadratic_symmetric(radius)
    if kind == "public_sparse_degree8":
        return fit_relu_sparse_even_power_polynomial(radius, num_samples=num_samples)
    if kind.startswith("uniform_ls_degree"):
        fit_degree = int(kind.removeprefix("uniform_ls_degree"))
        return trim_high_degree(fit_relu_power_polynomial(fit_degree, (-radius, radius), num_samples=num_samples), tol=trim_tol)
    if kind.startswith("empirical_ls_degree"):
        if empirical_samples is None:
            raise ValueError(f"{kind} requires empirical_samples")
        fit_degree = int(kind.removeprefix("empirical_ls_degree"))
        x = np.asarray(empirical_samples, dtype=np.float64).reshape(-1)
        design = np.polynomial.polynomial.polyvander(x, fit_degree)
        coeffs, *_ = np.linalg.lstsq(design, relu(x), rcond=None)
        return trim_high_degree(coeffs.astype(np.float64), tol=trim_tol)
    raise ValueError(f"unsupported ReLU polynomial kind: {kind!r}")


def choose_interval(pre_activation: np.ndarray, fallback: tuple[float, float] = (-3.0, 3.0)) -> tuple[float, float]:
    q = float(np.quantile(np.abs(pre_activation), 0.995))
    radius = max(abs(fallback[0]), abs(fallback[1]), min(8.0, np.ceil(q)))
    return (-radius, radius)


def out_of_interval_fraction(x: np.ndarray, interval: tuple[float, float]) -> float:
    lo, hi = interval
    return float(np.mean((x < lo) | (x > hi)))
