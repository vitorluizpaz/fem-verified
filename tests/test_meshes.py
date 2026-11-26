import numpy as np
import ufl
from dolfinx import fem
from mpi4py import MPI
import pytest

from fem_verified.cases import get_case


def _area(mesh) -> float:
    local = fem.assemble_scalar(fem.form(ufl.as_ufl(1.0) * ufl.dx(domain=mesh)))
    return mesh.comm.allreduce(local, op=MPI.SUM)


def test_unit_square_area():
    mesh = get_case("square").mesh(4)
    assert _area(mesh) == pytest.approx(1.0)


def test_lshape_area():
    """The L-shape is the unit square minus a quarter, so its area is 3/4."""
    mesh = get_case("lshape").mesh(8)
    assert _area(mesh) == pytest.approx(0.75)

    tdim = mesh.topology.dim
    assert mesh.topology.index_map(tdim).size_local > 0
    assert np.isclose(mesh.geometry.dim, 2)
