"""Poisson problem with a manufactured solution.

We solve

    -Δu = f        in Ω
     u  = 0        on ∂Ω

with the manufactured solution

    u(x, y) = sin(w x) sin(w y),   f = 2 w² sin(w x) sin(w y).

Since the exact solution is known, the discretization error can be measured
directly and the observed convergence rate can be compared with the theory:
for Lagrange elements of degree p, the L² error should decay like h^(p+1)
and the H¹ seminorm error like h^p.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass

import numpy as np
import ufl
from dolfinx import default_scalar_type, fem
from dolfinx import mesh as dmesh
from dolfinx.fem.petsc import LinearProblem
from dolfinx.mesh import Mesh
from mpi4py import MPI


@dataclass(frozen=True)
class Solution:
    """Result of one Poisson solve on one mesh."""

    mesh: Mesh
    uh: fem.Function
    order: int
    wave: float
    error_l2: float
    error_h1: float
    dofs: int


def _linear_problem(a, L, bc, prefix: str) -> fem.Function:
    """Solve the linear system, tolerating small DOLFINx API differences."""
    kwargs: dict[str, object] = {}
    signature = inspect.signature(LinearProblem)
    if "petsc_options_prefix" in signature.parameters:  # required from 0.11 on
        kwargs["petsc_options_prefix"] = prefix

    problem = LinearProblem(
        a,
        L,
        bcs=[bc],
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
        **kwargs,
    )
    return problem.solve()


def solve_poisson(mesh: Mesh, order: int, wave: float = np.pi) -> Solution:
    """Solve the manufactured Poisson problem and return errors.

    ``wave`` is the frequency of the manufactured solution. It must be an
    integer multiple of π so that the solution vanishes on the boundary of
    the unit square (wave = π) and of the L-shaped domain (wave = 2π).
    """
    V = fem.functionspace(mesh, ("Lagrange", order))
    trial = ufl.TrialFunction(V)
    test = ufl.TestFunction(V)

    x = ufl.SpatialCoordinate(mesh)
    exact = ufl.sin(wave * x[0]) * ufl.sin(wave * x[1])
    f = 2.0 * wave**2 * exact

    a = ufl.inner(ufl.grad(trial), ufl.grad(test)) * ufl.dx
    L = ufl.inner(f, test) * ufl.dx

    # Homogeneous Dirichlet on every exterior facet. No facet tags needed,
    # which keeps the Gmsh case free of physical-group bookkeeping.
    fdim = mesh.topology.dim - 1
    mesh.topology.create_connectivity(fdim, mesh.topology.dim)
    facets = dmesh.exterior_facet_indices(mesh.topology)
    dofs = fem.locate_dofs_topological(V, fdim, facets)
    bc = fem.dirichletbc(default_scalar_type(0.0), dofs, V)

    uh = _linear_problem(a, L, bc, prefix=f"poisson_{order}")

    # Measure the error against the symbolic exact solution, evaluated at the
    # quadrature points. Interpolating the exact solution into V first would
    # compare u_h with its interpolant, which underestimates the error (the
    # difference superconverges by one order).
    error_measure = ufl.dx(
        domain=mesh, metadata={"quadrature_degree": 2 * order + 2}
    )
    diff = uh - exact

    l2_local = fem.assemble_scalar(
        fem.form(ufl.inner(diff, diff) * error_measure)
    )
    h1_local = fem.assemble_scalar(
        fem.form(ufl.inner(ufl.grad(diff), ufl.grad(diff)) * error_measure)
    )
    l2_sq = mesh.comm.allreduce(l2_local, op=MPI.SUM)
    h1_sq = mesh.comm.allreduce(h1_local, op=MPI.SUM)

    return Solution(
        mesh=mesh,
        uh=uh,
        order=order,
        wave=wave,
        error_l2=float(np.sqrt(l2_sq)),
        error_h1=float(np.sqrt(h1_sq)),
        dofs=V.dofmap.index_map.size_global * V.dofmap.index_map_bs,
    )
