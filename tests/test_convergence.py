import pytest

from fem_verified.cases import get_case
from fem_verified.convergence import fitted_rate, run_convergence


@pytest.mark.parametrize(
    ("order", "expected_l2", "expected_h1"),
    [(1, 2.0, 1.0), (2, 3.0, 2.0)],
)
def test_square_convergence_order(order, expected_l2, expected_h1):
    """Observed rates must match the theory for Lagrange elements."""
    rows = run_convergence(get_case("square"), order, start=8, levels=3)

    assert fitted_rate(rows, "error_l2") == pytest.approx(expected_l2, abs=0.15)
    assert fitted_rate(rows, "error_h1") == pytest.approx(expected_h1, abs=0.15)


def test_lshape_convergence_order():
    """The Gmsh L-shape must reach the same orders as the square.

    The mesh is structured and the solution is smooth, so there is no reason
    for the rates to be worse than on the unit square.
    """
    rows = run_convergence(get_case("lshape"), order=1, start=8, levels=3)

    assert fitted_rate(rows, "error_l2") == pytest.approx(2.0, abs=0.15)
    assert fitted_rate(rows, "error_h1") == pytest.approx(1.0, abs=0.15)
