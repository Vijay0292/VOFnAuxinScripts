"""Reproducible reduced VirtualLeaf-style auxin growth case.

This is a tissue-level demonstrator, not a replacement for the C++ solver.
It couples auxin diffusion and decay to anisotropic cell growth.  The
resulting figure and CSV are suitable for checking a paper workflow.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def laplacian(field: np.ndarray) -> np.ndarray:
    # Reflecting boundaries avoid artificial concentration loss at the tissue edge.
    padded = np.pad(field, 1, mode="reflect")
    return (
        padded[1:-1, 2:]
        + padded[1:-1, :-2]
        + padded[2:, 1:-1]
        + padded[:-2, 1:-1]
        - 4.0 * field
    )


def simulate(steps: int, seed: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, float]]]:
    rng = np.random.default_rng(seed)
    nx, ny = 48, 18
    dt = 0.05
    dx = 1.0
    diffusion = 0.18
    auxin_decay = 0.035
    source_strength = 1.6
    base_growth = 0.003
    auxin_growth = 0.040
    half_saturation = 0.35
    turgor = 0.85
    wall_resistance = 0.55
    anisotropy = 2.8

    auxin = np.zeros((ny, nx), dtype=float)
    length = np.ones((ny, nx), dtype=float)
    width = np.ones((ny, nx), dtype=float)
    source = np.exp(-np.arange(nx, dtype=float) / 3.0)[None, :]
    source = np.repeat(source, ny, axis=0)
    source *= 1.0 + 0.015 * rng.standard_normal((ny, nx))
    source = np.maximum(source, 0.0)

    history: list[dict[str, float]] = []
    for step in range(steps + 1):
        if step:
            auxin += dt * (diffusion * laplacian(auxin) / dx**2 - auxin_decay * auxin + source_strength * source)
            auxin = np.maximum(auxin, 0.0)

            auxin_response = auxin / (half_saturation + auxin)
            pressure_factor = turgor / (turgor + wall_resistance)
            growth = (base_growth + auxin_growth * auxin_response) * pressure_factor
            length *= np.exp(anisotropy * growth * dt)
            width *= np.exp(growth * dt)

        history.append(
            {
                "time": step * dt,
                "mean_auxin": float(auxin.mean()),
                "tip_auxin": float(auxin[:, 0].mean()),
                "leaf_length": float(length.sum(axis=1).mean()),
                "leaf_width": float(width.sum(axis=0).mean()),
            }
        )

    return auxin, length, width, history


def write_outputs(output_dir: Path, auxin: np.ndarray, length: np.ndarray, width: np.ndarray, history: list[dict[str, float]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "auxin_growth_timeseries.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    figure, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    rows, columns = auxin.shape
    x_edges = np.arange(columns + 1)
    y_edges = np.arange(rows + 1)

    def draw_cell_field(axis: plt.Axes, values: np.ndarray, title: str, color_label: str, cmap: str) -> None:
        image = axis.pcolormesh(x_edges, y_edges, values, cmap=cmap, shading="flat", edgecolors="white", linewidth=0.18)
        axis.set_title(title)
        axis.set_xlabel("Tissue position (cell units)")
        axis.set_ylabel("Cell row (cell units)")
        axis.set_xlim(0, columns)
        axis.set_ylim(0, rows)
        axis.set_aspect("equal")
        axis.set_xticks(np.arange(0, columns + 1, 8))
        axis.set_yticks(np.arange(0, rows + 1, 3))
        figure.colorbar(image, ax=axis, label=color_label, pad=0.02)

    draw_cell_field(axes[0], auxin, "Auxin concentration by cell", "Auxin concentration (a.u.)", "viridis")
    draw_cell_field(axes[1], length, "Longitudinal growth by cell", "Normalized cell length $L/L_0$", "magma")

    times = [row["time"] for row in history]
    axes[2].plot(times, [row["mean_auxin"] for row in history], label="mean auxin")
    axes[2].plot(times, [row["tip_auxin"] for row in history], label="tip auxin")
    axes[2].set_title("Auxin dynamics")
    axes[2].set_xlabel("Time (model time units)")
    axes[2].set_ylabel("Auxin concentration (a.u.)")
    axes[2].legend(frameon=False)

    figure.savefig(output_dir / "auxin_growth_case.png", dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a reduced auxin-driven VirtualLeaf-style case.")
    parser.add_argument("--steps", type=int, default=400, help="Number of explicit time steps.")
    parser.add_argument("--output", type=Path, default=Path("python_case_output"), help="Output directory.")
    args = parser.parse_args()
    if args.steps < 1 or args.steps > 10000:
        parser.error("--steps must be between 1 and 10000")

    auxin, length, width, history = simulate(args.steps)
    write_outputs(args.output, auxin, length, width, history)
    final = history[-1]
    print(f"Wrote {args.output / 'auxin_growth_case.png'}")
    print(f"Wrote {args.output / 'auxin_growth_timeseries.csv'}")
    print(f"Final mean auxin: {final['mean_auxin']:.4f}")
    print(f"Final mean tissue length: {final['leaf_length']:.4f}")


if __name__ == "__main__":
    main()
