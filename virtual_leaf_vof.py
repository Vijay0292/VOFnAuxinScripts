"""Small standalone VOF water-air advection case.

This file is intentionally separate from the auxin-growth example. It is a
finite-volume volume-of-fluid demonstrator: alpha is the water fraction in
each cell and 1-alpha is the air fraction. It does not solve pressure or
surface tension, so it should not be presented as a full CFD solver.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def advect_fraction(alpha: np.ndarray, u: np.ndarray, v: np.ndarray, dt: float, dx: float, dy: float) -> np.ndarray:
    """Advect alpha with first-order conservative donor-cell fluxes."""
    rows, columns = alpha.shape
    flux_x = np.zeros((rows, columns + 1), dtype=float)
    flux_y = np.zeros((rows + 1, columns), dtype=float)

    u_faces = np.zeros((rows, columns + 1), dtype=float)
    u_faces[:, 1:-1] = 0.5 * (u[:, :-1] + u[:, 1:])
    positive_u = u_faces >= 0.0
    left_state = np.concatenate((alpha[:, :1], alpha), axis=1)
    right_state = np.concatenate((alpha, alpha[:, -1:]), axis=1)
    upwind_x = np.where(positive_u, left_state, right_state)
    flux_x[:, 1:-1] = u_faces[:, 1:-1] * upwind_x[:, 1:-1] * dt * dy

    v_faces = np.zeros((rows + 1, columns), dtype=float)
    v_faces[1:-1] = 0.5 * (v[:-1] + v[1:])
    positive_v = v_faces >= 0.0
    lower_state = np.concatenate((alpha[:1], alpha), axis=0)
    upper_state = np.concatenate((alpha, alpha[-1:]), axis=0)
    upwind_y = np.where(positive_v, lower_state, upper_state)
    flux_y[1:-1] = v_faces[1:-1] * upwind_y[1:-1] * dt * dx

    updated = alpha - (flux_x[:, 1:] - flux_x[:, :-1]) / (dx * dy)
    updated -= (flux_y[1:] - flux_y[:-1]) / (dx * dy)
    return np.clip(updated, 0.0, 1.0)


def simulate(steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, float]]]:
    columns, rows = 120, 60
    dx = dy = 1.0
    dt = 0.35
    x, y = np.meshgrid(np.arange(columns) + 0.5, np.arange(rows) + 0.5)

    # Rectangular computational domain with a rectangular water slug entering
    # the left side. The remaining cells are air.
    alpha = ((x >= 6.0) & (x < 30.0) & (y >= 20.0) & (y < 40.0)).astype(float)
    u = np.full_like(alpha, 0.85)
    v = 0.28 * np.sin(2.0 * np.pi * x / columns)
    history: list[dict[str, float]] = []

    for step in range(steps + 1):
        history.append(
            {
                "time": step * dt,
                "water_volume": float(alpha.sum() * dx * dy),
                "mean_water_fraction": float(alpha.mean()),
                "mixed_cells": float(np.count_nonzero((alpha > 1e-6) & (alpha < 1.0 - 1e-6))),
            }
        )
        if step < steps:
            alpha = advect_fraction(alpha, u, v, dt, dx, dy)

    return alpha, u, v, history


def write_outputs(output_dir: Path, alpha: np.ndarray, u: np.ndarray, v: np.ndarray, history: list[dict[str, float]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "vof_water_air_timeseries.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    rows, columns = alpha.shape
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    x_edges = np.arange(columns + 1)
    y_edges = np.arange(rows + 1)

    image = axes[0].pcolormesh(
        x_edges,
        y_edges,
        alpha,
        shading="flat",
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        edgecolors="white",
        linewidth=0.08,
    )
    axes[0].contour(alpha, levels=[0.5], colors="crimson", linewidths=1.2, extent=(0, columns, 0, rows))
    axes[0].set_title("VOF water fraction $\\alpha$")
    axes[0].set_xlabel("Cell column")
    axes[0].set_ylabel("Cell row")
    axes[0].set_xlim(0, columns)
    axes[0].set_ylim(0, rows)
    axes[0].set_aspect("equal")
    figure.colorbar(image, ax=axes[0], label="water fraction (air = 1 - $\\alpha$)")

    times = [row["time"] for row in history]
    initial_volume = history[0]["water_volume"]
    axes[1].plot(times, [row["water_volume"] for row in history], label="water volume")
    axes[1].axhline(initial_volume, color="black", linestyle="--", linewidth=1, label="initial volume")
    axes[1].set_title("Water-volume conservation")
    axes[1].set_xlabel("Time")
    axes[1].set_ylabel("Volume (cell-area units)")
    axes[1].legend(frameon=False)

    figure.savefig(output_dir / "vof_water_air_case.png", dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a standalone VOF water-air advection case.")
    parser.add_argument("--steps", type=int, default=180, help="Number of advection steps.")
    parser.add_argument("--output", type=Path, default=Path("vof_case_output"), help="Output directory.")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")

    alpha, u, v, history = simulate(args.steps)
    write_outputs(args.output, alpha, u, v, history)
    initial_volume = history[0]["water_volume"]
    final_volume = history[-1]["water_volume"]
    print(f"Wrote {args.output / 'vof_water_air_case.png'}")
    print(f"Wrote {args.output / 'vof_water_air_timeseries.csv'}")
    print(f"Initial water volume: {initial_volume:.4f}")
    print(f"Final water volume: {final_volume:.4f}")
    print(f"Relative volume change: {(final_volume - initial_volume) / initial_volume:.3e}")


if __name__ == "__main__":
    main()
