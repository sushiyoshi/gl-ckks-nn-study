from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from src.polynomial import (
    eval_power_polynomial,
    fit_relu_power_polynomial,
    fit_relu_quadratic_symmetric,
    fit_relu_sparse_even_power_polynomial,
    polynomial_degree,
    trim_high_degree,
)


def test_eval_power_polynomial_uses_ascending_coefficients() -> None:
    x = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    actual = eval_power_polynomial(x, np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(actual, np.array([1.0, 6.0, 17.0]))
    assert float(eval_power_polynomial(2.0, np.array([1.0, 2.0, 3.0]))) == 17.0


def test_fit_relu_quadratic_symmetric_closed_form() -> None:
    coeffs = fit_relu_quadratic_symmetric(4.0)
    np.testing.assert_allclose(coeffs, np.array([3.0 * 4.0 / 32.0, 0.5, 15.0 / (32.0 * 4.0)]))


def test_symmetric_cubic_relu_fit_has_tiny_cubic_coefficient() -> None:
    coeffs = fit_relu_power_polynomial(3, (-4.0, 4.0), num_samples=20001)
    assert abs(float(coeffs[3])) < 1e-10


def test_trim_high_degree_keeps_constant_term() -> None:
    np.testing.assert_allclose(trim_high_degree(np.array([1.0, 2.0, 1e-12]), tol=1e-10), np.array([1.0, 2.0]))
    np.testing.assert_allclose(trim_high_degree(np.array([1e-12]), tol=1e-10), np.array([1e-12]))


def test_polynomial_degree_and_legacy_n_grid_argument() -> None:
    assert polynomial_degree(np.array([1.0, 0.0, 1e-12]), tol=1e-10) == 0
    coeffs = fit_relu_power_polynomial(3, (-3.0, 3.0), 4001)
    assert coeffs.shape == (4,)


def test_public_sparse_degree8_coefficients_are_dense_ascending() -> None:
    coeffs = fit_relu_sparse_even_power_polynomial(3.0)
    assert coeffs.shape == (9,)
    assert coeffs[1] == 0.5
    assert coeffs[3] == 0.0
    assert coeffs[5] == 0.0
    assert coeffs[7] == 0.0
    active = {i for i, value in enumerate(coeffs) if abs(float(value)) >= 1e-10}
    assert active == {0, 1, 2, 4, 8}


def test_public_sparse_degree8_rejects_non_positive_radius() -> None:
    try:
        fit_relu_sparse_even_power_polynomial(0.0)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def load_compare_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "67_compare_gl_ffn_relu_approximations.py"
    spec = importlib.util.spec_from_file_location("compare_gl_ffn_relu_approximations", path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_privacy_mode_default_policy_values() -> None:
    module = load_compare_script()
    assert module.default_radius_source("pt-ct", None) == "empirical_quantile"
    assert module.default_radius_source("ct-ct", None) == "fixed"
    assert module.default_relu_kind("pt-ct", "empirical_ls_degree8", "uniform_ls_degree8") == "empirical_ls_degree8"
    assert module.default_relu_kind("ct-ct", "empirical_ls_degree8", "uniform_ls_degree8") == "uniform_ls_degree8"


def test_ctct_warning_for_empirical_fit_and_radius(capsys) -> None:
    module = load_compare_script()
    warning = module.warn_if_ctct_model_dependent_fit(
        "ct-ct",
        "empirical_ls_degree8",
        "empirical_quantile",
        False,
    )
    captured = capsys.readouterr()
    assert "model_dependent_fit" in warning
    assert "empirical_radius" in warning
    assert "WARNING: ct-ct mode with model/data-dependent ReLU approximation" in captured.err


def test_ctct_acknowledged_warning_still_logs(capsys) -> None:
    module = load_compare_script()
    warning = module.warn_if_ctct_model_dependent_fit(
        "ct-ct",
        "empirical_ls_degree8",
        "fixed",
        False,
        allow_acknowledged=True,
    )
    captured = capsys.readouterr()
    assert warning == "model_dependent_fit"
    assert "ACKNOWLEDGED: WARNING" in captured.err
