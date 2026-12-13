"""Compare auxin growth with and without the reduced VOF coupling."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from virtual_leaf_auxin_case import simulate as simulate_without_vof
from virtual_leaf_coupled_case import simulate as simulate_with_vof


def run_comparison(steps: int, seed: int) -> tuple[list[dict[str, float]], dict[str, float]]:
    coupled_dt = 0.18
    no_vof_dt = 0.05
    no_vof_steps = round(steps * coupled_dt / no_vof_dt)
    _, _, _, no_vof_history = simulate_without_vof(no_vof_steps, seed=seed)
    _, _, _, with_vof_history = simulate_with_vof(steps, seed=seed)
    no_vof_initial = no_vof_history[0]["leaf_length"]
    with_vof_initial = with_vof_history[0]["mean_cell_length"]
    rows: list[dict[str, float]] = []

    no_vof_times = np.array([row["time"] for row in no_vof_history])
    coupled_times = np.array([row["time"] for row in with_vof_history])
    no_vof_growth = np.interp(
        coupled_times,
        no_vof_times,
        [row["leaf_length"] / no_vof_initial for row in no_vof_history],
    )
    no_vof_auxin = np.interp(
        coupled_times,
        no_vof_times,
        [row["mean_auxin"] for row in no_vof_history],
    )

    for index, with_vof in enumerate(with_vof_history):
        no_vof_growth_at_time = no_vof_growth[index]
        with_vof_growth = with_vof["mean_cell_length"] / with_vof_initial
        rows.append(
            {
                "time": with_vof["time"],
                "growth_without_vof": no_vof_growth_at_time,
                "growth_with_vof": with_vof_growth,
                "mean_auxin_without_vof": no_vof_auxin[index],
                "mean_auxin_with_vof": with_vof["mean_auxin"],
                "water_fraction_with_vof": with_vof["mean_water_fraction"],
                "growth_difference_percent": (
                    100.0
                    * (with_vof_growth - no_vof_growth_at_time)
                    / no_vof_growth_at_time
                ),
            }
        )

    final = rows[-1]
    summary = {
        "final_growth_without_vof": final["growth_without_vof"],
        "final_growth_with_vof": final["growth_with_vof"],
        "final_growth_difference_percent": final["growth_difference_percent"],
        "final_water_fraction_with_vof": final["water_fraction_with_vof"],
    }
    return rows, summary


def write_outputs(
    output_dir: Path,
    rows: list[dict[str, float]],
    summary: dict[str, float],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "vof_comparison_timeseries.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    times = [row["time"] for row in rows]
    without_vof = [row["growth_without_vof"] for row in rows]
    with_vof = [row["growth_with_vof"] for row in rows]
    difference = [row["growth_difference_percent"] for row in rows]
    water = [row["water_fraction_with_vof"] for row in rows]

    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    axes[0, 0].plot(times, without_vof, label="Without VOF", linewidth=2)
    axes[0, 0].plot(times, with_vof, label="With VOF", linewidth=2)
    axes[0, 0].set_title("Normalized longitudinal growth")
    axes[0, 0].set_xlabel("Time (model units)")
    axes[0, 0].set_ylabel("Mean cell length $L/L_0$")
    axes[0, 0].legend(frameon=False)
    axes[0, 0].grid(alpha=0.25)

    axes[0, 1].plot(times, difference, color="darkred", linewidth=2)
    axes[0, 1].axhline(0.0, color="black", linestyle="--", linewidth=1)
    axes[0, 1].set_title("VOF growth effect")
    axes[0, 1].set_xlabel("Time (model units)")
    axes[0, 1].set_ylabel("Difference with VOF (%)")
    axes[0, 1].grid(alpha=0.25)

    axes[1, 0].plot(
        times,
        [row["mean_auxin_without_vof"] for row in rows],
        label="Without VOF",
    )
    axes[1, 0].plot(
        times,
        [row["mean_auxin_with_vof"] for row in rows],
        label="With VOF",
    )
    axes[1, 0].set_title("Mean auxin comparison")
    axes[1, 0].set_xlabel("Time (model units)")
    axes[1, 0].set_ylabel("Auxin concentration (a.u.)")
    axes[1, 0].legend(frameon=False)
    axes[1, 0].grid(alpha=0.25)

    axes[1, 1].plot(times, water, color="steelblue", linewidth=2)
    axes[1, 1].set_title("Water fraction in VOF case")
    axes[1, 1].set_xlabel("Time (model units)")
    axes[1, 1].set_ylabel("Mean water fraction $\\alpha$")
    axes[1, 1].set_ylim(0.0, 1.0)
    axes[1, 1].grid(alpha=0.25)

    figure.savefig(output_dir / "vof_vs_no_vof_comparison.png", dpi=200)
    plt.close(figure)
    (output_dir / "summary.txt").write_text(
        "Comparison summary\n"
        f"Final normalized growth without VOF: {summary['final_growth_without_vof']:.6f}\n"
        f"Final normalized growth with VOF: {summary['final_growth_with_vof']:.6f}\n"
        f"Final growth difference: {summary['final_growth_difference_percent']:.3f}%\n"
        f"Final mean water fraction with VOF: {summary['final_water_fraction_with_vof']:.6f}\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare the auxin model with and without reduced VOF coupling."
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=180,
        help="Number of time steps in each case.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="Random seed shared by both cases.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("vof_comparison_output"),
        help="Output directory.",
    )
    args = parser.parse_args()
    if args.steps < 1 or args.steps > 10000:
        parser.error("--steps must be between 1 and 10000")

    rows, summary = run_comparison(args.steps, args.seed)
    write_outputs(args.output, rows, summary)
    print(f"Wrote {args.output / 'vof_vs_no_vof_comparison.png'}")
    print(f"Wrote {args.output / 'vof_comparison_timeseries.csv'}")
    print(f"Wrote {args.output / 'summary.txt'}")
    print(
        f"Final growth without VOF: "
        f"{summary['final_growth_without_vof']:.4f} L/L0"
    )
    print(
        f"Final growth with VOF: "
        f"{summary['final_growth_with_vof']:.4f} L/L0"
    )
    print(
        f"VOF growth difference: "
        f"{summary['final_growth_difference_percent']:.2f}%"
    )


if __name__ == "__main__":
    main()
