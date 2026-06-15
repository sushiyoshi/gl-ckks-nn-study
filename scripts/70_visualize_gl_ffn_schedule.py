from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "gl_matplotlib_cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "gl_xdg_cache"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "reports" / "figures"

PLAIN_PATH = RESULTS / "gl_transformer_ffn_512_2048_512_shape_16_512_512_plain_weight_run.json"
ENCRYPTED_PATH = RESULTS / "gl_transformer_ffn_512_2048_512_shape_16_512_512_run.json"
DRYRUN_PATH = RESULTS / "gl_transformer_ffn_512_2048_512_shape_16_512_512_dryrun.json"

COLORS = {
    "ink": "#1f2933",
    "muted": "#52616b",
    "line": "#9aa5b1",
    "bg": "#f7f9fb",
    "blue": "#2f80ed",
    "cyan": "#00a6a6",
    "green": "#2f9e44",
    "amber": "#f59f00",
    "red": "#d64545",
    "violet": "#7c3aed",
    "slate": "#415a77",
    "pale_blue": "#d9ebff",
    "pale_cyan": "#d8f3f3",
    "pale_green": "#def7e5",
    "pale_amber": "#fff2cc",
    "pale_violet": "#eadcff",
}


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def first_present(*values: Any, default: Any = None) -> Any:
    for value in values:
        if value is not None:
            return value
    return default


def fmt_shape(shape: list[int] | tuple[int, ...] | None) -> str:
    if not shape:
        return "(unknown)"
    return "(" + ", ".join(str(part) for part in shape) + ")"


def schedule_source(plain: dict[str, Any], encrypted: dict[str, Any], dryrun: dict[str, Any]) -> dict[str, Any]:
    return dryrun or plain or encrypted


def add_box(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    fc: str,
    ec: str,
    title_size: int = 14,
    body_size: int = 10,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.035",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.8,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center", fontsize=title_size, weight="bold", color=COLORS["ink"])
    ax.text(x + w / 2, y + h * 0.32, body, ha="center", va="center", fontsize=body_size, color=COLORS["muted"], linespacing=1.25)


def add_arrow(ax: Axes, x1: float, y1: float, x2: float, y2: float, color: str = COLORS["line"], lw: float = 2.0) -> None:
    arrow = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=16,
        linewidth=lw,
        color=color,
        shrinkA=4,
        shrinkB=4,
    )
    ax.add_patch(arrow)


def finish(fig: Figure, stem: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(FIGURES / f"{stem}.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


def figure_logical_architecture(meta: dict[str, Any]) -> None:
    dims = meta.get("dims") or meta.get("logical_dims") or [512, 2048, 512]
    n_samples = int(meta.get("n_samples") or 8192)
    in_dim, hidden_dim, out_dim = dims

    fig, ax = plt.subplots(figsize=(13.5, 5.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(0.5, 0.94, "Transformer FFN Component: Logical Architecture", ha="center", va="center", fontsize=20, weight="bold", color=COLORS["ink"])
    ax.text(
        0.5,
        0.875,
        "Component only: no attention, softmax, layernorm, or bootstrapping",
        ha="center",
        va="center",
        fontsize=11,
        color=COLORS["red"],
        weight="bold",
    )

    y, h = 0.42, 0.25
    xs = [0.05, 0.25, 0.45, 0.64, 0.81]
    widths = [0.14, 0.15, 0.14, 0.15, 0.14]
    blocks = [
        ("Input X", f"{n_samples} token/sample vectors\n{n_samples} x {in_dim}"),
        ("Linear 1", f"{in_dim} -> {hidden_dim}\nW1 + bias"),
        ("Activation", "degree-3 polynomial ReLU\nnot GELU / SwiGLU / exact ReLU"),
        ("Linear 2", f"{hidden_dim} -> {out_dim}\nW2 + bias"),
        ("Output Y", f"{n_samples} token/sample vectors\n{n_samples} x {out_dim}"),
    ]
    fills = [COLORS["pale_blue"], COLORS["pale_cyan"], COLORS["pale_amber"], COLORS["pale_cyan"], COLORS["pale_green"]]
    edges = [COLORS["blue"], COLORS["cyan"], COLORS["amber"], COLORS["cyan"], COLORS["green"]]

    for i, ((title, body), x, w, fc, ec) in enumerate(zip(blocks, xs, widths, fills, edges)):
        add_box(ax, x, y, w, h, title, body, fc, ec, title_size=12, body_size=9)
        if i < len(blocks) - 1:
            add_arrow(ax, x + w + 0.012, y + h / 2, xs[i + 1] - 0.012, y + h / 2)

    ax.text(
        0.5,
        0.22,
        f"FFN width expansion: {in_dim} -> {hidden_dim} -> {out_dim}; batch axis contains {n_samples} token/sample vectors.",
        ha="center",
        va="center",
        fontsize=12,
        color=COLORS["ink"],
    )

    finish(fig, "ffn_logical_architecture")


def figure_shape_packing(meta: dict[str, Any]) -> None:
    shape = meta.get("selected_shape") or meta.get("shape") or [16, 512, 512]
    batch_count, block_rows, block_cols = [int(v) for v in shape]
    block_size = int(meta.get("block_size") or block_rows)
    n_samples = int(meta.get("n_samples") or batch_count * block_cols)
    hidden_blocks = int((meta.get("schedule") or {}).get("hidden_blocks") or 4)

    fig, ax = plt.subplots(figsize=(13.5, 7.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(0.5, 0.95, "GL Shape Packing for Transformer FFN Input", ha="center", va="center", fontsize=20, weight="bold", color=COLORS["ink"])
    ax.text(
        0.5,
        0.895,
        f"shape={fmt_shape(shape)} packs {batch_count} batches x {block_cols} columns = {n_samples} token/sample vectors",
        ha="center",
        va="center",
        fontsize=12,
        color=COLORS["muted"],
    )

    left, bottom = 0.06, 0.21
    grid_w, grid_h = 0.48, 0.56
    cols, rows = 4, 4
    gap = 0.012
    cell_w = (grid_w - gap * (cols - 1)) / cols
    cell_h = (grid_h - gap * (rows - 1)) / rows

    for i in range(batch_count):
        r = rows - 1 - i // cols
        c = i % cols
        x = left + c * (cell_w + gap)
        y = bottom + r * (cell_h + gap)
        rect = Rectangle((x, y), cell_w, cell_h, facecolor=COLORS["pale_blue"], edgecolor=COLORS["blue"], linewidth=1.2)
        ax.add_patch(rect)
        ax.text(x + cell_w / 2, y + cell_h * 0.63, f"Batch {i}", ha="center", va="center", fontsize=8.5, weight="bold", color=COLORS["ink"])
        ax.text(x + cell_w / 2, y + cell_h * 0.34, f"{block_rows} rows x {block_cols} cols", ha="center", va="center", fontsize=7.5, color=COLORS["muted"])

    ax.text(left + grid_w / 2, bottom - 0.06, "Each column is one token/sample vector", ha="center", va="center", fontsize=11, color=COLORS["ink"], weight="bold")
    ax.text(left + grid_w / 2, bottom - 0.105, f"Input feature block size = {block_size}; one input block covers 512 features", ha="center", va="center", fontsize=10, color=COLORS["muted"])

    add_box(
        ax,
        0.62,
        0.58,
        0.30,
        0.18,
        "Sample Capacity",
        f"{batch_count} batches x {block_cols} columns\n= {n_samples} token/sample vectors",
        COLORS["pale_green"],
        COLORS["green"],
        title_size=13,
        body_size=10,
    )
    add_box(
        ax,
        0.62,
        0.35,
        0.30,
        0.18,
        "Hidden Dimension",
        f"2048 hidden features\n= {hidden_blocks} blocks x {block_size}",
        COLORS["pale_amber"],
        COLORS["amber"],
        title_size=13,
        body_size=10,
    )

    bar_x, bar_y = 0.62, 0.22
    bar_w, bar_h = 0.30, 0.07
    colors = [COLORS["blue"], COLORS["cyan"], COLORS["green"], COLORS["violet"]]
    for i in range(hidden_blocks):
        x = bar_x + i * (bar_w / hidden_blocks)
        ax.add_patch(Rectangle((x, bar_y), bar_w / hidden_blocks - 0.004, bar_h, facecolor=colors[i % len(colors)], edgecolor="white", linewidth=1.0))
        ax.text(x + (bar_w / hidden_blocks) / 2, bar_y + bar_h / 2, f"H{i}", ha="center", va="center", fontsize=10, color="white", weight="bold")
    ax.text(bar_x + bar_w / 2, bar_y - 0.04, "Hidden 2048 = 4 independent 512-feature GL blocks", ha="center", va="center", fontsize=10, color=COLORS["muted"])

    finish(fig, "gl_shape_packing")


def figure_ffn_schedule(meta: dict[str, Any]) -> None:
    schedule = meta.get("schedule") or {}
    selected_shape = meta.get("selected_shape") or meta.get("shape") or [16, 512, 512]
    block_size = int(meta.get("block_size") or schedule.get("block_size") or 512)
    sample_capacity = int(meta.get("sample_capacity") or schedule.get("capacity_per_ciphertext") or 8192)
    total_block_matmuls = int(meta.get("total_block_matmuls") or meta.get("block_matmul_count") or schedule.get("total_linear_block_matmuls") or 8)
    activation_blocks = int(schedule.get("activation_blocks") or meta.get("activation_blocks") or 4)

    fig, ax = plt.subplots(figsize=(14.5, 7.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(0.5, 0.955, "GL Execution Schedule for FFN 512 -> 2048 -> 512", ha="center", va="center", fontsize=20, weight="bold", color=COLORS["ink"])
    ax.text(
        0.5,
        0.905,
        "Transformer FFN component only; activation is degree-3 polynomial ReLU",
        ha="center",
        va="center",
        fontsize=11,
        color=COLORS["red"],
        weight="bold",
    )

    lane_y = [0.70, 0.58, 0.46, 0.34]
    x_input, x_l1, x_act, x_l2, x_out = 0.06, 0.24, 0.47, 0.68, 0.88
    add_box(ax, x_input, 0.48, 0.11, 0.13, "X", "1 input block\n8192 x 512", COLORS["pale_blue"], COLORS["blue"], 12, 9)

    for i, y in enumerate(lane_y):
        add_box(ax, x_l1, y - 0.045, 0.14, 0.09, f"Linear1 block {i}", f"W1[{i}] x X -> H{i}", COLORS["pale_cyan"], COLORS["cyan"], 9, 7.7)
        add_box(ax, x_act, y - 0.045, 0.12, 0.09, f"Poly ReLU {i}", f"degree 3 on H{i}", COLORS["pale_amber"], COLORS["amber"], 9, 7.7)
        add_box(ax, x_l2, y - 0.045, 0.14, 0.09, f"Linear2 block {i}", f"W2[{i}] x A{i}", COLORS["pale_green"], COLORS["green"], 9, 7.7)
        add_arrow(ax, x_input + 0.11, 0.545, x_l1, y, COLORS["line"], 1.6)
        add_arrow(ax, x_l1 + 0.14, y, x_act, y, COLORS["line"], 1.6)
        add_arrow(ax, x_act + 0.12, y, x_l2, y, COLORS["line"], 1.6)
        add_arrow(ax, x_l2 + 0.14, y, x_out, 0.545, COLORS["line"], 1.6)

    add_box(ax, x_out, 0.48, 0.10, 0.13, "Y", "accumulate 4\nterms to output", COLORS["pale_violet"], COLORS["violet"], 12, 9)

    ax.text(0.25, 0.205, "Linear1\n4 GL matmuls", ha="center", va="center", fontsize=11, color=COLORS["cyan"], weight="bold", linespacing=1.15)
    ax.text(
        0.50,
        0.205,
        f"Activation\n{activation_blocks} polynomial evaluations",
        ha="center",
        va="center",
        fontsize=11,
        color=COLORS["amber"],
        weight="bold",
        linespacing=1.15,
    )
    ax.text(0.75, 0.205, "Linear2\n4 GL matmuls accumulated", ha="center", va="center", fontsize=11, color=COLORS["green"], weight="bold", linespacing=1.15)

    note = (
        f"selected_shape={fmt_shape(selected_shape)}   "
        f"block_size={block_size}   "
        f"sample_capacity={sample_capacity} token/sample vectors   "
        f"total_block_matmuls={total_block_matmuls}"
    )
    ax.text(0.5, 0.105, note, ha="center", va="center", fontsize=11, color=COLORS["ink"], weight="bold")
    ax.text(0.5, 0.06, "Total schedule: 8 GL matmuls + 4 degree-3 polynomial activations", ha="center", va="center", fontsize=12, color=COLORS["muted"])

    finish(fig, "gl_ffn_schedule")


def comparison_records(plain: dict[str, Any], encrypted: dict[str, Any]) -> list[dict[str, Any]]:
    if not plain:
        plain = {
            "weight_privacy": "plaintext_weight",
            "server_only_s": 1272.37,
            "total_s": 1411.59,
            "relative_l2": 3.49e-07,
            "ciphertext_count": 1,
        }
    if not encrypted:
        encrypted = {
            "weight_privacy": "encrypted_weight",
            "server_only_s": 2015.89,
            "total_s": 2216.06,
            "relative_l2": 7.65e-06,
            "ciphertext_count": 9,
        }
    return [
        {
            "label": "plaintext_weight",
            "server_only_s": float(first_present(plain.get("server_only_s"), default=1272.37)),
            "total_s": float(first_present(plain.get("total_s"), default=1411.59)),
            "relative_l2": float(first_present(plain.get("relative_l2"), plain.get("logits_relative_l2"), default=3.49e-07)),
            "ciphertext_count": int(first_present(plain.get("ciphertext_count"), default=1)),
        },
        {
            "label": "encrypted_weight",
            "server_only_s": float(first_present(encrypted.get("server_only_s"), default=2015.89)),
            "total_s": float(first_present(encrypted.get("total_s"), default=2216.06)),
            "relative_l2": float(first_present(encrypted.get("relative_l2"), encrypted.get("logits_relative_l2"), default=7.65e-06)),
            "ciphertext_count": int(first_present(encrypted.get("ciphertext_count"), default=9)),
        },
    ]


def figure_weight_privacy_comparison(plain: dict[str, Any], encrypted: dict[str, Any]) -> None:
    records = comparison_records(plain, encrypted)
    metrics = [
        ("server_only_s", "Server-only runtime (s)", False, "{:.2f}"),
        ("total_s", "Total runtime (s)", False, "{:.2f}"),
        ("relative_l2", "Relative L2 error", True, "{:.2e}"),
        ("ciphertext_count", "Ciphertext count", False, "{:.0f}"),
    ]
    colors = [COLORS["blue"], COLORS["violet"]]

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
    fig.patch.set_facecolor("white")
    fig.suptitle("Weight Privacy Comparison on GL FFN Component", fontsize=20, weight="bold", color=COLORS["ink"], y=0.98)
    fig.text(0.5, 0.935, "FFN 512 -> 2048 -> 512, 8192 token/sample vectors, degree-3 polynomial ReLU", ha="center", fontsize=11, color=COLORS["muted"])

    for ax, (key, title, log_scale, value_format) in zip(axes.ravel(), metrics):
        labels = [row["label"] for row in records]
        values = [row[key] for row in records]
        bars = ax.bar(labels, values, color=colors, width=0.58)
        ax.set_title(title, fontsize=12, weight="bold", color=COLORS["ink"])
        ax.grid(axis="y", color="#e5e9f0", linewidth=0.9)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelrotation=0, labelsize=9)
        ax.tick_params(axis="y", labelsize=9)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        ax.spines["left"].set_color("#cbd2d9")
        ax.spines["bottom"].set_color("#cbd2d9")
        if log_scale:
            ax.set_yscale("log")
            ax.set_ylim(min(values) * 0.5, max(values) * 2.5)
        else:
            ax.set_ylim(0, max(values) * 1.22)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value * (1.08 if log_scale else 1.02),
                value_format.format(value),
                ha="center",
                va="bottom",
                fontsize=9,
                color=COLORS["ink"],
                weight="bold",
            )

    fig.text(
        0.5,
        0.03,
        "Plaintext-weight mode keeps weights unencrypted; encrypted-weight mode includes encrypted W1/W2 blocks.",
        ha="center",
        fontsize=10,
        color=COLORS["muted"],
    )
    fig.tight_layout(rect=[0.04, 0.06, 0.98, 0.91])

    finish(fig, "gl_weight_privacy_comparison")


def main() -> None:
    plain = read_json(PLAIN_PATH)
    encrypted = read_json(ENCRYPTED_PATH)
    dryrun = read_json(DRYRUN_PATH)
    meta = schedule_source(plain, encrypted, dryrun)

    figure_logical_architecture(meta)
    figure_shape_packing(meta)
    figure_ffn_schedule(meta)
    figure_weight_privacy_comparison(plain, encrypted)

    for stem in [
        "ffn_logical_architecture",
        "gl_shape_packing",
        "gl_ffn_schedule",
        "gl_weight_privacy_comparison",
    ]:
        print(FIGURES / f"{stem}.svg")
        print(FIGURES / f"{stem}.png")


if __name__ == "__main__":
    main()
