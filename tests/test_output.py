from fem_verified.cases import get_case
from fem_verified.output import write_vtx
from fem_verified.poisson import solve_poisson


def test_vtx_is_written(tmp_path):
    solution = solve_poisson(get_case("square").mesh(4), order=1)
    path = write_vtx(solution, tmp_path / "solution.bp")

    assert path.is_dir()
    assert any(path.iterdir())
