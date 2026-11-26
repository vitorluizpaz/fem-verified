"""Convergence studies: refine the mesh and measure the observed order."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from dolfinx.mesh import Mesh

from fem_verified.cases import Case
from fem_verified.poisson import solve_poisson


@dataclass(frozen=True)
class Row:
    n: int
    h: float
    dofs: int
    error_l2: float
    error_h1: float
    rate_l2: float | None = None
    rate_h1: float | None = None


def _rate(previous: Row, current: Row, attribute: str) -> float:
    num = getattr(previous, attribute)
    den = getattr(current, attribute)
    return math.log(num / den) / math.log(previous.h / current.h)


def run_convergence(
    case: Case,
    order: int,
    start: int = 8,
    levels: int = 4,
) -> list[Row]:
    """Solve on a sequence of uniformly refined meshes (h = 1/n).

    Consecutive rows are compared pairwise: rate = log(e_prev / e) /
    log(h_prev / h), which is the standard estimate of the observed order.
    """
    if start < 1:
        raise ValueError("start must be a positive integer")
    if levels < 2:
        raise ValueError("a convergence study needs at least two levels")

    rows: list[Row] = []
    previous: Row | None = None
    for level in range(levels):
        n = start * 2**level
        mesh: Mesh = case.mesh(n)
        solution = solve_poisson(mesh, order=order, wave=case.wave)
        row = Row(
            n=n,
            h=1.0 / n,
            dofs=solution.dofs,
            error_l2=solution.error_l2,
            error_h1=solution.error_h1,
        )
        if previous is not None:
            row = replace(
                row,
                rate_l2=_rate(previous, row, "error_l2"),
                rate_h1=_rate(previous, row, "error_h1"),
            )
        rows.append(row)
        previous = row
    return rows


def fitted_rate(rows: list[Row], attribute: str) -> float:
    """Least-squares slope of log(error) against log(h)."""
    hs = np.log([row.h for row in rows])
    errors = np.log([getattr(row, attribute) for row in rows])
    slope, _ = np.polyfit(hs, errors, 1)
    return float(slope)
