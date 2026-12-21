"""Reduced coupled VOF and auxin-growth demonstrator.

Auxin drives growth, local water fraction modifies effective turgor, and the
growth field adds a small upward velocity to the VOF field. It is a promising
coupling prototype, not a validated multiphase CFD solver.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from virtual_leaf_vof import advect_fraction


def laplacian(field: np.ndarray) -> np.ndarray:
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
    # Shared parameters used in both configurations.
    columns, rows = 48, 18
    dt = 0.05
    dx = dy = 1.0
    diffusion = 0.18
    auxin_decay = 0.035
    source_strength = 1.6
    base_growth = 0.003
    auxin_growth = 0.040
    half_saturation = 0.35
    turgor = 0.85
    wall_resistance = 0.55
    anisotropy = 2.8

    x, y = np.meshgrid(np.arange(columns) + 0.5, np.arange(rows) + 0.5)
    auxin = np.zeros((rows, columns), dtype=float)
    alpha = (y < 11.0).astype(float)
    length = np.ones_like(alpha)
    width = np.ones_like(alpha)
    source = np.exp(-x / 3.0) * (
        1.0 + 0.015 * rng.standard_normal((rows, columns))
    )
    source = np.maximum(source, 0.0)
    base_u = np.full_like(alpha, 0.22)
    base_v = 0.035 * np.sin(2.0 * np.pi * x / columns)

    history: list[dict[str, float]] = []
    for step in range(steps + 1):
        auxin_response = auxin / (half_saturation + auxin)
        water_pressure = 0.25 + 0.75 * alpha
        pressure_factor = (turgor * water_pressure) / (turgor * water_pressure + wall_resistance)
        growth = (base_growth + auxin_growth * auxin_response) * pressure_factor

        history.append(
            {
                "time": step * dt,
                "mean_auxin": float(auxin.mean()),
                "mean_water_fraction": float(alpha.mean()),
                "water_volume": float(alpha.sum()),
                "mixed_cells": float(np.count_nonzero((alpha > 1e-6) & (alpha < 1.0 - 1e-6))),
                "mean_growth_rate": float(growth.mean()),
                "mean_cell_length": float(length.mean()),
            }
        )
        if step == steps:
            break

        auxin += dt * (diffusion * laplacian(auxin) - auxin_decay * auxin + source_strength * source)
        auxin = np.maximum(auxin, 0.0)
        length *= np.exp(anisotropy * growth * dt)
        width *= np.exp(growth * dt)

        # Tissue expansion contributes a small upward fluid velocity.
        growth_velocity = 0.08 * growth / max(float(growth.max()), 1e-12)
        alpha = advect_fraction(alpha, base_u, base_v + growth_velocity, dt, dx, dy)

    return alpha, auxin, length, history


def write_outputs(output_dir: Path, alpha: np.ndarray, auxin: np.ndarray, length: np.ndarray, history: list[dict[str, float]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "coupled_vof_auxin_timeseries.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    rows, columns = alpha.shape
    x_edges = np.arange(columns + 1)
    y_edges = np.arange(rows + 1)
    figure, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)

    image = axes[0, 0].pcolormesh(x_edges, y_edges, alpha, cmap="Blues", vmin=0, vmax=1, shading="flat", edgecolors="white", linewidth=0.08)
    axes[0, 0].contour(alpha, levels=[0.5], colors="crimson", linewidths=1.5, extent=(0, columns, 0, rows))
    axes[0, 0].set_title("Coupled water fraction $\\alpha$ on rectangular domain")
    axes[0, 0].set_xlabel("Cell column")
    axes[0, 0].set_ylabel("Cell row")
    axes[0, 0].set_xlim(0, columns)
    axes[0, 0].set_ylim(0, rows)
    axes[0, 0].set_aspect("equal")
    figure.colorbar(image, ax=axes[0, 0], label="water fraction (air = $1-\\alpha$)")

    image = axes[0, 1].pcolormesh(x_edges, y_edges, auxin, cmap="viridis", shading="flat", edgecolors="white", linewidth=0.08)
    axes[0, 1].set_title("Auxin concentration by cell")
    axes[0, 1].set_xlabel("Cell column")
    axes[0, 1].set_ylabel("Cell row")
    axes[0, 1].set_aspect("equal")
    figure.colorbar(image, ax=axes[0, 1], label="auxin (a.u.)")

    times = [row["time"] for row in history]
    axes[1, 0].plot(times, [row["mean_auxin"] for row in history], label="mean auxin (a.u.)")
    axes[1, 0].plot(times, [row["mean_water_fraction"] for row in history], label="mean water fraction")
    axes[1, 0].plot(times, [row["mean_cell_length"] for row in history], label="mean cell length")
    axes[1, 0].set_title("Coupled state variables")
    axes[1, 0].set_xlabel("Time (model units)")
    axes[1, 0].set_ylabel("Normalized value")
    axes[1, 0].legend(frameon=False)
    axes[1, 0].grid(alpha=0.25)

    axes[1, 1].scatter(alpha.ravel(), length.ravel(), c=auxin.ravel(), cmap="viridis", s=10, alpha=0.7)
    axes[1, 1].set_title("Water availability and cell length")
    axes[1, 1].set_xlabel("Local water fraction $\\alpha$")
    axes[1, 1].set_ylabel("Local cell length $L/L_0$")
    axes[1, 1].grid(alpha=0.25)

    figure.savefig(output_dir / "coupled_vof_auxin_case.png", dpi=200)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a reduced coupled VOF and auxin-growth case.")
    parser.add_argument("--steps", type=int, default=180, help="Number of coupled time steps.")
    parser.add_argument("--output", type=Path, default=Path("coupled_case_output"), help="Output directory.")
    args = parser.parse_args()
    if args.steps < 1 or args.steps > 10000:
        parser.error("--steps must be between 1 and 10000")

    alpha, auxin, length, history = simulate(args.steps)
    write_outputs(args.output, alpha, auxin, length, history)
    print(f"Wrote {args.output / 'coupled_vof_auxin_case.png'}")
    print(f"Wrote {args.output / 'coupled_vof_auxin_timeseries.csv'}")
    print(f"Final mean auxin: {history[-1]['mean_auxin']:.4f} a.u.")
    print(f"Final mean water fraction: {history[-1]['mean_water_fraction']:.4f}")
    print(f"Final mean cell length: {history[-1]['mean_cell_length']:.4f} L/L0")


if __name__ == "__main__":
    main()
