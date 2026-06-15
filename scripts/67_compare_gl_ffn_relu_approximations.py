from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.polynomial import (
    eval_power_polynomial,
    fit_relu_power_polynomial,
    fit_relu_sparse_even_power_polynomial,
    fit_relu_quadratic_symmetric,
    polynomial_degree,
    relu,
    trim_high_degree,
)

MODEL_DEPENDENT_WARNING = (
    "WARNING: ct-ct mode with model/data-dependent ReLU approximation. "
    "The polynomial coefficients or radius may reveal statistics of z1 = XW1 + b1. "
    "This may weaken model privacy claims. "
    "Use uniform_ls_degree8 with fixed radius for the recommended ct-ct default."
)


def make_synthetic(n_in: int, n_hidden: int, n_out: int, n_samples: int, seed: int, scale: float):
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, scale, size=(n_samples, n_in)).astype(np.float64)
    w1 = rng.normal(0.0, scale / max(n_in, 1) ** 0.5, size=(n_in, n_hidden)).astype(np.float64)
    b1 = rng.normal(0.0, scale * 0.05, size=(n_hidden,)).astype(np.float64)
    w2 = rng.normal(0.0, scale / max(n_hidden, 1) ** 0.5, size=(n_hidden, n_out)).astype(np.float64)
    b2 = rng.normal(0.0, scale * 0.05, size=(n_out,)).astype(np.float64)
    return x, w1, b1, w2, b2


def load_arrays(path: Path):
    data = np.load(path)
    return (
        data["x"].astype(np.float64),
        data["w1"].astype(np.float64),
        data["b1"].astype(np.float64),
        data["w2"].astype(np.float64),
        data["b2"].astype(np.float64),
    )


def choose_radius(z1: np.ndarray) -> float:
    return float(max(3.0, min(8.0, np.ceil(np.quantile(np.abs(z1), 0.995)))))


def active_exponents(coeffs: np.ndarray, tol: float) -> tuple[int, ...]:
    return tuple(i for i, c in enumerate(np.asarray(coeffs, dtype=np.float64)) if abs(float(c)) >= tol)


def estimate_ct_ct_cost(exponents: tuple[int, ...]) -> tuple[int, int]:
    positive = {power for power in exponents if power > 1}
    if not positive:
        return 0, 0
    if positive <= {2}:
        return 1, 1
    if positive <= {2, 4}:
        return 2, 2
    if positive <= {2, 4, 8}:
        return 3, 3
    if positive <= {2, 4, 6}:
        return 3, 3
    if positive <= {2, 4, 6, 8}:
        return 4, 3
    return max(0, max(positive) - 1), max(positive)


def clean_coeffs(coeffs: np.ndarray, tol: float) -> np.ndarray:
    values = np.asarray(coeffs, dtype=np.float64).copy()
    values[np.abs(values) < tol] = 0.0
    return trim_high_degree(values, tol=tol)


def is_model_dependent_kind(kind: str) -> bool:
    return "empirical_ls_" in kind or "downstream_weighted" in kind


def warn_if_ctct_model_dependent_fit(
    inference_mode: str,
    relu_kind: str,
    radius_source: str,
    per_hidden: bool,
    *,
    downstream_weighted_fit: bool = False,
    allow_acknowledged: bool = False,
) -> str:
    if inference_mode != "ct-ct":
        return "none"
    reasons: list[str] = []
    if "empirical_ls_" in relu_kind:
        reasons.append("model_dependent_fit")
    if radius_source == "empirical_quantile":
        reasons.append("empirical_radius")
    if per_hidden:
        reasons.append("per_hidden")
    if downstream_weighted_fit:
        reasons.append("downstream_weighted")
    if not reasons:
        return "none"
    prefix = "ACKNOWLEDGED: " if allow_acknowledged else ""
    print(prefix + MODEL_DEPENDENT_WARNING, file=sys.stderr)
    print("privacy_warning_reasons=" + ",".join(reasons), file=sys.stderr)
    return "|".join(reasons)


def default_radius_source(inference_mode: str, radius_source: str | None) -> str:
    return radius_source or ("empirical_quantile" if inference_mode == "pt-ct" else "fixed")


def default_relu_kind(inference_mode: str, ptct_relu_kind: str, ctct_relu_kind: str) -> str:
    return ptct_relu_kind if inference_mode == "pt-ct" else ctct_relu_kind


def ffn_metrics(
    name: str,
    z1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    y_relu: np.ndarray,
    h_relu: np.ndarray,
    h_approx: np.ndarray,
    coeffs: np.ndarray,
    radius: float,
    tol: float,
    inference_mode: str,
    radius_source: str,
    uses_model_dependent_coefficients: bool,
    uses_data_dependent_coefficients: bool,
    privacy_recommended_default: bool,
    privacy_warning: str,
) -> dict[str, Any]:
    act_err = h_approx - h_relu
    y_approx = h_approx @ w2 + b2
    y_err = y_approx - y_relu
    output_abs_l2 = float(np.linalg.norm(y_err))
    y_norm = float(np.linalg.norm(y_relu))
    degree = polynomial_degree(coeffs, tol=tol)
    exponents = active_exponents(coeffs, tol=tol)
    hadamard_mults, multiplicative_depth = estimate_ct_ct_cost(exponents)
    c0 = float(coeffs[0]) if len(coeffs) else 0.0
    bias_absorb = c0 * np.sum(w2, axis=0)
    near_zero = np.abs(z1) < 0.05
    sign_mismatch_like = float(np.mean(h_approx[near_zero])) if np.any(near_zero) else float("nan")
    return {
        "kind": name,
        "inference_mode": inference_mode,
        "radius_source": radius_source,
        "radius": float(radius),
        "uses_model_dependent_coefficients": uses_model_dependent_coefficients,
        "uses_data_dependent_coefficients": uses_data_dependent_coefficients,
        "coefficients_public": True,
        "privacy_recommended_default": privacy_recommended_default,
        "privacy_warning": privacy_warning,
        "effective_degree": degree,
        "active_exponents": "{" + ",".join(str(v) for v in exponents) + "}",
        "estimated_ct_ct_hadamard_mults": hadamard_mults,
        "estimated_multiplicative_depth": multiplicative_depth,
        "estimated_hadamard_mults": hadamard_mults,
        "activation_mse": float(np.mean(act_err * act_err)),
        "activation_mae": float(np.mean(np.abs(act_err))),
        "activation_max_abs": float(np.max(np.abs(act_err))),
        "output_abs_l2": output_abs_l2,
        "y_relu_l2": y_norm,
        "output_rel_l2": float(output_abs_l2 / y_norm) if y_norm != 0.0 else float("nan"),
        "ffn_output_rel_l2": float(output_abs_l2 / y_norm) if y_norm != 0.0 else float("nan"),
        "ffn_output_mae": float(np.mean(np.abs(y_err))),
        "ffn_output_max_abs": float(np.max(np.abs(y_err))),
        "coeff_l1_norm": float(np.sum(np.abs(coeffs))),
        "coeff_linf_norm": float(np.max(np.abs(coeffs))) if len(coeffs) else 0.0,
        "p0": float(eval_power_polynomial(0.0, coeffs)),
        "fraction_sign_mismatch_like": sign_mismatch_like,
        "c0": c0,
        "bias_absorb_l2": float(np.linalg.norm(bias_absorb)),
        "bias_absorb_max_abs": float(np.max(np.abs(bias_absorb))),
        "coeffs_ascending": "[" + ", ".join(f"{float(c):.12g}" for c in coeffs) + "]",
    }


def chebyshev_power(radius: float, degree: int, num_samples: int) -> np.ndarray:
    xs = np.linspace(-radius, radius, num_samples, dtype=np.float64)
    ys = relu(xs)
    cheb = np.polynomial.Chebyshev.fit(xs, ys, degree, domain=[-radius, radius])
    return cheb.convert(kind=np.polynomial.Polynomial).coef.astype(np.float64)


def empirical_power_fit(z1: np.ndarray, degree: int) -> np.ndarray:
    x = z1.reshape(-1).astype(np.float64)
    design = np.polynomial.polynomial.polyvander(x, degree)
    target = relu(x)
    coeffs, *_ = np.linalg.lstsq(design, target, rcond=None)
    return coeffs.astype(np.float64)


def downstream_weighted_power_fit(z1: np.ndarray, w2: np.ndarray, degree: int) -> np.ndarray:
    target = relu(z1) @ w2
    columns = []
    current = np.ones_like(z1, dtype=np.float64)
    for power in range(degree + 1):
        if power == 0:
            current = np.ones_like(z1, dtype=np.float64)
        elif power == 1:
            current = z1
        else:
            current = current * z1
        columns.append((current @ w2).reshape(-1))
    design = np.stack(columns, axis=1)
    coeffs, *_ = np.linalg.lstsq(design, target.reshape(-1), rcond=None)
    return coeffs.astype(np.float64)


def per_hidden_quadratic(
    z1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    y_relu: np.ndarray,
    h_relu: np.ndarray,
    tol: float,
    inference_mode: str,
    radius_source: str,
    privacy_warning: str,
) -> dict[str, Any]:
    axes = tuple(range(z1.ndim - 1))
    radii = np.maximum(3.0, np.minimum(8.0, np.ceil(np.quantile(np.abs(z1), 0.995, axis=axes))))
    c0 = 3.0 * radii / 32.0
    c1 = np.full_like(radii, 0.5, dtype=np.float64)
    c2 = 15.0 / (32.0 * radii)
    # In GL integration, per-hidden plaintext vectors could be applied as
    # Hadamard plaintext coefficients after the hidden activation layout exists.
    h_approx = c0 + c1 * z1 + c2 * z1 * z1
    act_err = h_approx - h_relu
    y_approx = h_approx @ w2 + b2
    y_err = y_approx - y_relu
    output_abs_l2 = float(np.linalg.norm(y_err))
    y_norm = float(np.linalg.norm(y_relu))
    bias_absorb = c0 @ w2
    exponents = (0, 1, 2)
    hadamard_mults, multiplicative_depth = estimate_ct_ct_cost(exponents)
    return {
        "kind": "per_hidden_quadratic_closed_form",
        "inference_mode": inference_mode,
        "radius_source": radius_source,
        "radius": f"per-hidden min={float(np.min(radii)):.0f} max={float(np.max(radii)):.0f}",
        "uses_model_dependent_coefficients": True,
        "uses_data_dependent_coefficients": True,
        "coefficients_public": True,
        "privacy_recommended_default": False,
        "privacy_warning": privacy_warning,
        "effective_degree": 2,
        "active_exponents": "{0,1,2}",
        "estimated_ct_ct_hadamard_mults": hadamard_mults,
        "estimated_multiplicative_depth": multiplicative_depth,
        "estimated_hadamard_mults": hadamard_mults,
        "activation_mse": float(np.mean(act_err * act_err)),
        "activation_mae": float(np.mean(np.abs(act_err))),
        "activation_max_abs": float(np.max(np.abs(act_err))),
        "output_abs_l2": output_abs_l2,
        "y_relu_l2": y_norm,
        "output_rel_l2": float(output_abs_l2 / y_norm) if y_norm != 0.0 else float("nan"),
        "ffn_output_rel_l2": float(output_abs_l2 / y_norm) if y_norm != 0.0 else float("nan"),
        "ffn_output_mae": float(np.mean(np.abs(y_err))),
        "ffn_output_max_abs": float(np.max(np.abs(y_err))),
        "coeff_l1_norm": float(np.sum(np.abs(c0)) + np.sum(np.abs(c1)) + np.sum(np.abs(c2))),
        "coeff_linf_norm": float(max(np.max(np.abs(c0)), np.max(np.abs(c1)), np.max(np.abs(c2)))),
        "p0": f"per-hidden mean={float(np.mean(c0)):.6g}",
        "fraction_sign_mismatch_like": float(np.mean(h_approx[np.abs(z1) < 0.05])) if np.any(np.abs(z1) < 0.05) else float("nan"),
        "c0": f"per-hidden mean={float(np.mean(c0)):.6g}",
        "bias_absorb_l2": float(np.linalg.norm(bias_absorb)),
        "bias_absorb_max_abs": float(np.max(np.abs(bias_absorb))),
        "coeffs_ascending": "per-hidden [c0_j, 0.5, c2_j]",
        "radius_min": float(np.min(radii)),
        "radius_max": float(np.max(radii)),
        "radius_mean": float(np.mean(radii)),
    }


def print_table(rows: list[dict[str, Any]]) -> None:
    headers = [
        "kind",
        "mode",
        "radius_source",
        "radius",
        "model_dep",
        "data_dep",
        "public",
        "rec_default",
        "privacy_warning",
        "eff_deg",
        "active_exp",
        "had_mults",
        "depth",
        "act_mse",
        "act_mae",
        "act_max",
        "out_abs_l2",
        "y_relu_l2",
        "out_rel_l2",
        "out_mae",
        "out_max",
        "coef_l1",
        "coef_linf",
        "P(0)",
        "near0_mean",
        "bias_c0_l2",
    ]
    data: list[list[str]] = []
    for row in rows:
        data.append(
            [
                str(row["kind"]),
                str(row["inference_mode"]),
                str(row["radius_source"]),
                str(row["radius"]),
                str(row["uses_model_dependent_coefficients"]),
                str(row["uses_data_dependent_coefficients"]),
                str(row["coefficients_public"]),
                str(row["privacy_recommended_default"]),
                str(row["privacy_warning"]),
                str(row["effective_degree"]),
                str(row["active_exponents"]),
                str(row["estimated_ct_ct_hadamard_mults"]),
                str(row["estimated_multiplicative_depth"]),
                f"{row['activation_mse']:.6e}",
                f"{row['activation_mae']:.6e}",
                f"{row['activation_max_abs']:.6e}",
                f"{row['output_abs_l2']:.6e}",
                f"{row['y_relu_l2']:.6e}",
                f"{row['output_rel_l2']:.6e}",
                f"{row['ffn_output_mae']:.6e}",
                f"{row['ffn_output_max_abs']:.6e}",
                f"{row['coeff_l1_norm']:.6e}",
                f"{row['coeff_linf_norm']:.6e}",
                str(row["p0"]) if isinstance(row["p0"], str) else f"{row['p0']:.6e}",
                f"{row['fraction_sign_mismatch_like']:.6e}",
                f"{row['bias_absorb_l2']:.6e}",
            ]
        )
    widths = [len(header) for header in headers]
    for item in data:
        widths = [max(width, len(value)) for width, value in zip(widths, item)]
    print(" | ".join(header.ljust(width) for header, width in zip(headers, widths)))
    print("-+-".join("-" * width for width in widths))
    for item in data:
        print(" | ".join(value.ljust(width) for value, width in zip(item, widths)))
    print()
    print("c0 bias absorption: a global c0 contributes c0 * sum_hidden(W2) to layer-2 bias.")
    print("This script reports that vector norm but does not modify b2.")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-in", type=int, default=512)
    parser.add_argument("--n-hidden", type=int, default=2048)
    parser.add_argument("--n-out", type=int, default=512)
    parser.add_argument("--n-samples", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scale", type=float, default=0.5)
    parser.add_argument("--input-npz", type=Path, help="optional npz containing x,w1,b1,w2,b2")
    parser.add_argument("--num-samples", type=int, default=20001, help="fit/evaluation grid samples for LS polynomials")
    parser.add_argument("--tol", type=float, default=1e-10)
    parser.add_argument("--degrees", nargs="+", type=int, default=[2, 4, 6, 8])
    parser.add_argument("--inference-mode", choices=["pt-ct", "ct-ct"], default="pt-ct")
    parser.add_argument("--fixed-radius", type=float, default=3.0)
    parser.add_argument("--radius-source", choices=["fixed", "empirical_quantile"])
    parser.add_argument(
        "--ptct-relu-kind",
        choices=[
            "empirical_ls_degree8",
            "empirical_ls_degree6",
            "empirical_ls_degree4",
            "empirical_ls_degree2",
            "uniform_ls_degree8",
            "quadratic_closed_form",
        ],
        default="empirical_ls_degree8",
    )
    parser.add_argument(
        "--ctct-relu-kind",
        choices=[
            "public_sparse_degree8",
            "uniform_ls_degree8",
            "uniform_ls_degree6",
            "quadratic_closed_form",
            "empirical_ls_degree8",
            "empirical_ls_degree6",
            "empirical_ls_degree4",
            "empirical_ls_degree2",
        ],
        default="uniform_ls_degree8",
    )
    parser.add_argument("--allow-ctct-model-dependent-fit", action="store_true")
    parser.add_argument("--empirical-fit", action="store_true")
    parser.add_argument("--downstream-weighted-fit", action="store_true")
    parser.add_argument("--include-degree5-chebyshev", action="store_true")
    parser.add_argument("--per-hidden-quadratic", action="store_true")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()

    if args.input_npz is not None:
        x, w1, b1, w2, b2 = load_arrays(args.input_npz)
    else:
        x, w1, b1, w2, b2 = make_synthetic(args.n_in, args.n_hidden, args.n_out, args.n_samples, args.seed, args.scale)

    z1 = x @ w1 + b1
    radius_source = default_radius_source(args.inference_mode, args.radius_source)
    radius = choose_radius(z1) if radius_source == "empirical_quantile" else float(args.fixed_radius)
    h_relu = relu(z1)
    y_relu = h_relu @ w2 + b2

    for degree in args.degrees:
        if degree < 0:
            raise ValueError(f"degree must be non-negative, got {degree}")

    candidate_kinds: list[str] = []
    if args.inference_mode == "pt-ct":
        candidate_kinds = [f"empirical_ls_degree{degree}" for degree in args.degrees]
        if args.ptct_relu_kind not in candidate_kinds:
            candidate_kinds.insert(0, args.ptct_relu_kind)
        if args.empirical_fit:
            for degree in args.degrees:
                kind = f"empirical_ls_degree{degree}"
                if kind not in candidate_kinds:
                    candidate_kinds.append(kind)
    else:
        candidate_kinds = [args.ctct_relu_kind, "public_sparse_degree8", "uniform_ls_degree8", "uniform_ls_degree6", "quadratic_closed_form"]
        if args.ctct_relu_kind not in candidate_kinds:
            candidate_kinds.insert(0, args.ctct_relu_kind)
        if args.empirical_fit:
            for degree in args.degrees:
                kind = f"empirical_ls_degree{degree}"
                if kind not in candidate_kinds:
                    candidate_kinds.append(kind)

    if args.inference_mode == "pt-ct":
        for degree in args.degrees:
            kind = f"uniform_ls_degree{degree}"
            if kind not in candidate_kinds and not args.empirical_fit:
                candidate_kinds.append(kind)

    for degree in args.degrees:
        if degree in {4, 6, 8}:
            kind = f"chebyshev_degree{degree}"
            if kind not in candidate_kinds and args.inference_mode == "pt-ct" and not args.empirical_fit:
                candidate_kinds.append(kind)
    if args.include_degree5_chebyshev:
        candidate_kinds.append("degree5_chebyshev")

    if args.downstream_weighted_fit:
        for degree in args.degrees:
            candidate_kinds.append(f"downstream_weighted_ls_degree{degree}")

    candidates: list[tuple[str, np.ndarray, bool, bool, str]] = []
    for kind in dict.fromkeys(candidate_kinds):
        if kind == "public_sparse_degree8":
            coeffs = fit_relu_sparse_even_power_polynomial(radius, num_samples=args.num_samples)
        elif kind == "quadratic_closed_form":
            coeffs = fit_relu_quadratic_symmetric(radius)
        elif kind.startswith("uniform_ls_degree"):
            degree = int(kind.removeprefix("uniform_ls_degree"))
            coeffs = fit_relu_power_polynomial(degree, (-radius, radius), num_samples=args.num_samples)
        elif kind.startswith("chebyshev_degree"):
            degree = int(kind.removeprefix("chebyshev_degree"))
            coeffs = chebyshev_power(radius, degree, args.num_samples)
        elif kind == "degree5_chebyshev":
            coeffs = chebyshev_power(radius, 5, args.num_samples)
        elif kind.startswith("empirical_ls_degree"):
            degree = int(kind.removeprefix("empirical_ls_degree"))
            coeffs = empirical_power_fit(z1, degree)
        elif kind.startswith("downstream_weighted_ls_degree"):
            degree = int(kind.removeprefix("downstream_weighted_ls_degree"))
            coeffs = downstream_weighted_power_fit(z1, w2, degree)
        else:
            raise ValueError(f"unsupported candidate kind: {kind}")
        coeffs = clean_coeffs(coeffs, args.tol)
        model_dependent = is_model_dependent_kind(kind)
        data_dependent = model_dependent
        warning = warn_if_ctct_model_dependent_fit(
            args.inference_mode,
            kind,
            radius_source,
            False,
            downstream_weighted_fit=kind.startswith("downstream_weighted_ls_degree"),
            allow_acknowledged=args.allow_ctct_model_dependent_fit,
        )
        candidates.append((kind, coeffs, model_dependent, data_dependent, warning))

    rows: list[dict[str, Any]] = []
    for name, coeffs, model_dependent, data_dependent, warning in candidates:
        h_approx = eval_power_polynomial(z1, coeffs)
        recommended = args.inference_mode == "ct-ct" and name == "uniform_ls_degree8" and radius_source == "fixed"
        rows.append(
            ffn_metrics(
                name,
                z1,
                w2,
                b2,
                y_relu,
                h_relu,
                h_approx,
                coeffs,
                radius,
                args.tol,
                args.inference_mode,
                radius_source,
                model_dependent,
                data_dependent,
                recommended,
                warning,
            )
        )

    if args.per_hidden_quadratic:
        warning = warn_if_ctct_model_dependent_fit(
            args.inference_mode,
            "per_hidden_quadratic_closed_form",
            radius_source,
            True,
            allow_acknowledged=args.allow_ctct_model_dependent_fit,
        )
        rows.append(per_hidden_quadratic(z1, w2, b2, y_relu, h_relu, args.tol, args.inference_mode, radius_source, warning))

    print(f"inference_mode: {args.inference_mode}")
    print(f"radius_source: {radius_source}")
    print(f"z1 radius used: {radius:.6g}")
    print_table(rows)
    if args.csv is not None:
        write_csv(args.csv, rows)


if __name__ == "__main__":
    main()
