"""
Controlled comparison: auxin-only growth vs auxin + reduced VOF coupling.

This is a reduced tissue-level sensitivity model, NOT a full CFD solver.
Both cases use identical grid, timestep, auxin parameters, initial tissue,
auxin source, random seed, and growth law. The only switch is whether the
water-fraction field modifies effective turgor and is advected.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# Shared numerical and model parameters for BOTH configurations.
NX, NY = 48, 18
DT = 0.05
DX = DY = 1.0
DIFFUSION = 0.18
AUXIN_DECAY = 0.035
SOURCE_STRENGTH = 1.6
BASE_GROWTH = 0.003
AUXIN_GROWTH = 0.040
HALF_SATURATION = 0.35
TURGOR = 0.85
WALL_RESISTANCE = 0.55
ANISOTROPY = 2.8

# Reduced VOF transport parameters. They are dimensionless model values.
BASE_U = 0.22
BASE_V_AMPLITUDE = 0.035
GROWTH_VELOCITY_SCALE = 0.08


def laplacian(field: np.ndarray) -> np.ndarray:
    padded = np.pad(field, 1, mode="reflect")
    return (
        padded[1:-1, 2:] + padded[1:-1, :-2]
        + padded[2:, 1:-1] + padded[:-2, 1:-1]
        - 4.0 * field
    )


def advect_fraction(
    alpha: np.ndarray, u: np.ndarray, v: np.ndarray,
    dt: float, dx: float, dy: float
) -> np.ndarray:
    """Conservative donor-cell advection; periodic x and no-flux y boundaries."""
    rows, cols = alpha.shape
    fx = np.zeros((rows, cols + 1), dtype=float)
    fy = np.zeros((rows + 1, cols), dtype=float)

    uf = np.zeros((rows, cols + 1), dtype=float)
    uf[:, 1:-1] = 0.5 * (u[:, :-1] + u[:, 1:])
    # Periodic x-boundary: the same flux enters one side as leaves the other.
    uf[:, 0] = uf[:, -1] = 0.5 * (u[:, -1] + u[:, 0])
    left = np.concatenate((alpha[:, -1:], alpha), axis=1)
    right = np.concatenate((alpha, alpha[:, :1]), axis=1)
    upwind_x = np.where(uf >= 0.0, left, right)
    fx[:, 1:-1] = uf[:, 1:-1] * upwind_x[:, 1:-1] * dt * dy
    fx[:, 0] = uf[:, 0] * upwind_x[:, 0] * dt * dy
    fx[:, -1] = fx[:, 0]

    vf = np.zeros((rows + 1, cols), dtype=float)
    vf[1:-1, :] = 0.5 * (v[:-1, :] + v[1:, :])
    lower = np.concatenate((alpha[:1, :], alpha), axis=0)
    upper = np.concatenate((alpha, alpha[-1:, :]), axis=0)
    upwind_y = np.where(vf >= 0.0, lower, upper)
    fy[1:-1, :] = vf[1:-1, :] * upwind_y[1:-1, :] * dt * dx

    updated = alpha - (fx[:, 1:] - fx[:, :-1]) / (dx * dy)
    updated -= (fy[1:, :] - fy[:-1, :]) / (dx * dy)

    # For the selected CFL and divergence-free prescribed velocity this should
    # not activate; report violations rather than silently hiding errors.
    if updated.min() < -1e-10 or updated.max() > 1.0 + 1e-10:
        raise RuntimeError(
            f"VOF boundedness violated: min={updated.min():.3e}, "
            f"max={updated.max():.3e}. Reduce DT or velocity."
        )
    return np.clip(updated, 0.0, 1.0)


def make_shared_initial_state(seed: int):
    """Create one common tissue mask and auxin source for both runs."""
    rng = np.random.default_rng(seed)
    x, y = np.meshgrid(np.arange(NX) + 0.5, np.arange(NY) + 0.5)

    # Fixed tissue footprint used for growth metrics in both cases.
    tissue_mask = (
        y < 8.0 + 0.8 * np.sin(2.0 * np.pi * x / NX)
