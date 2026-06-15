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
    fit_relu_quadratic_symmetric,
    polynomial_degree,
    relu,
)


def format_coeffs(coeffs: np.ndarray) -> str:
    return "[" + ", ".join(f"{float(c): .6e}" for c in coeffs) + "]"


def activation_metrics(coeffs: np.ndarray, radius: float, num_samples: int) -> dict[str, float]:
    xs = np.linspace(-radius, radius, num_samples, dtype=np.float64)
    err = eval_power_polynomial(xs, coeffs) - relu(xs)
    return {
        "activation_mse": float(np.mean(err * err)),
        "activation_mae": float(np.mean(np.abs(err))),
        "activation_max_abs": float(np.max(np.abs(err))),
        "p0": float(eval_power_polynomial(0.0, coeffs)),
    }


def build_rows(radii: list[float], num_samples: int, tol: float) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for radius in radii:
        candidates = [
            ("degree2_uniform_ls", fit_relu_power_polynomial(2, (-radius, radius), num_samples=num_samples)),
            ("degree3_uniform_ls", fit_relu_power_polynomial(3, (-radius, radius), num_samples=num_samples)),
            ("quadratic_closed_form", fit_relu_quadratic_symmetric(radius)),
        ]
        for name, coeffs in candidates:
            cubic = float(coeffs[3]) if len(coeffs) > 3 else 0.0
            row = {
                "radius": float(radius),
                "kind": name,
                "coeffs_ascending": format_coeffs(coeffs),
                "effective_degree": polynomial_degree(coeffs, tol=tol),
                "cubic_coefficient": cubic,
                "cubic_is_small": bool(abs(cubic) < tol) if len(coeffs) > 3 else None,
                **activation_metrics(coeffs, radius, num_samples),
            }
            rows.append(row)
    return rows


def print_table(rows: list[dict[str, Any]], tol: float) -> None:
    headers = [
        "R",
        "kind",
        "eff_deg",
        "mse",
        "mae",
        "max_abs",
        "P(0)",
        "cubic",
        "note",
        "coeffs ascending [c0,c1,...]",
    ]
    data: list[list[str]] = []
    for row in rows:
        note = ""
        if row["kind"] == "degree3_uniform_ls" and abs(float(row["cubic_coefficient"])) < tol:
            note = f"|c3| < {tol:g}; effectively quadratic"
        data.append(
            [
                f"{row['radius']:.0f}",
                str(row["kind"]),
                str(row["effective_degree"]),
                f"{row['activation_mse']:.6e}",
                f"{row['activation_mae']:.6e}",
                f"{row['activation_max_abs']:.6e}",
                f"{row['p0']:.6e}",
                f"{row['cubic_coefficient']:.6e}",
                note,
                str(row["coeffs_ascending"]),
            ]
        )
    widths = [len(header) for header in headers]
    for item in data:
        widths = [max(width, len(value)) for width, value in zip(widths, item)]
    print(" | ".join(header.ljust(width) for header, width in zip(headers, widths)))
    print("-+-".join("-" * width for width in widths))
    for item in data:
        print(" | ".join(value.ljust(width) for value, width in zip(item, widths)))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "radius",
        "kind",
        "coeffs_ascending",
        "effective_degree",
        "activation_mse",
        "activation_mae",
        "activation_max_abs",
        "p0",
        "cubic_coefficient",
        "cubic_is_small",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--radii", nargs="+", type=float, default=[3, 4, 5, 6, 7, 8])
    parser.add_argument("--num-samples", type=int, default=20001)
    parser.add_argument("--tol", type=float, default=1e-10)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()

    rows = build_rows(args.radii, args.num_samples, args.tol)
    print_table(rows, args.tol)
    if args.csv is not None:
        write_csv(args.csv, rows)


if __name__ == "__main__":
    main()
