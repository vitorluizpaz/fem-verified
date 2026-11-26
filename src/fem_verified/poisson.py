"""Poisson problem with a manufactured solution.

We solve

    -div(grad u) = f   in Omega
    u = 0              on the boundary

with the manufactured solution

    u(x, y) = sin(w x) sin(w y),   f = 2 w^2 sin(w x) sin(w y).

Since the exact solution is known, the discretization error can be measured
directly and compared with the theory: for Lagrange elements of degree p the
L2 error decays like h^(p+1) and the H1 seminorm error like h^p.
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
    """Solve the manufactured Poisson problem and return the errors.

    ``wave`` must be an integer multiple of pi so that the solution vanishes
    on the boundary: pi for the unit square, 2 pi for the L-shape.
    """
    V = fem.functionspace(mesh, ("Lagrange", order))
    trial = ufl.TrialFunction(V)
    test = ufl.TestFunction(V)

    x = ufl.SpatialCoordinate(mesh)
    exact = ufl.sin(wave * x[0]) * ufl.sin(wave * x[1])
    f = 2.0 * wave**2 * exact

    a = ufl.inner(ufl.grad(trial), ufl.grad(test)) * ufl.dx
    L = ufl.inner(f, test) * ufl.dx

    # Homogeneous Dirichlet on every exterior facet, so no facet tags are
    # needed. The connectivity has to be computed first; exterior_facet_indices
    # raises otherwise.
    fdim = mesh.topology.dim - 1
    mesh.topology.create_connectivity(fdim, mesh.topology.dim)
    facets = dmesh.exterior_facet_indices(mesh.topology)
    dofs = fem.locate_dofs_topological(V, fdim, facets)
    bc = fem.dirichletbc(default_scalar_type(0.0), dofs, V)

    uh = _linear_problem(a, L, bc, prefix=f"poisson_{order}")

    # Compare u_h with the symbolic exact solution, not with its interpolant.
    # Interpolating first would measure a superconvergent quantity and report
    # rates one order too high. The quadrature degree is set explicitly so the
    # sin terms are integrated accurately enough not to pollute the rate.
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
