# fem-verified

A small FEniCSx project about *trusting* a solver instead of believing it.

It solves a Poisson problem whose exact solution is known, refines the mesh,
and checks that the observed error decay matches the rate predicted by finite
element theory — on a structured square and on an unstructured L-shaped
domain generated with Gmsh. The convergence rates are asserted in the test
suite, so a regression in the solver (or in the formulation) fails CI.

**Stack:** Python, FEniCSx (DOLFINx), Gmsh, PETSc, NumPy, Matplotlib, Docker,
GitHub Actions.

## The problem

We solve the homogeneous Dirichlet problem

```
-Δu = f     in Ω
 u  = 0     on ∂Ω
```

with the manufactured solution

```
u(x, y) = sin(w x) sin(w y)
f(x, y) = 2 w² sin(w x) sin(w y)
```

Choosing `w = π` makes `u` vanish on the boundary of the unit square;
`w = 2π` does the same on the L-shaped domain. Because the exact solution is
known, the discretization error can be measured directly:

```
‖u_h − u‖_L2  and  |u_h − u|_H1
```

For Lagrange elements of degree `p` on a quasi-uniform mesh, the theory
predicts

| quantity | expected rate |
|---|---|
| L² error | `h^(p+1)` |
| H¹ seminorm error | `h^p` |

so P1 should show rates `(2, 1)` and P2 should show `(3, 2)`.

## Results

<!-- results:start -->
Generated with `make converge` (levels `n = 8, 16, 32, 64`):

| case | order | dofs (finest) | L² error | L² rate | H¹ error | H¹ rate |
|---|---|---|---|---|---|---|
| square | P1 | 4 225 | 3.380e-04 | 2.00 | 5.451e-02 | 1.00 |
| square | P2 | 16 641 | 1.075e-06 | 3.00 | 5.277e-04 | 2.00 |

The observed rates sit on the theoretical values to two decimals, which is
the point of the exercise. On the L-shaped domain (Gmsh, `n = 48`, P2) the
errors are `9.55e-06` in L² and `3.57e-03` in H¹.

![Convergence](docs/convergence.png)
<!-- results:end -->

## Quick start

DOLFINx is distributed as a compiled stack (MPI, PETSc, MPI-based meshing),
not as a plain PyPI wheel. The official Docker image is the path of least
resistance.

### Docker (recommended)

```bash
make test        # build the image and run the test suite
make converge    # write results/ and docs/convergence.png
make shell       # interactive shell in the image
```

Or without Make:

```bash
docker build -t fem-verified .
docker run --rm fem-verified pytest -q
docker run --rm fem-verified \
  fem-verified converge --case square --orders 1 2 --start 8 --levels 4
```

The image is `dolfinx/dolfinx:stable`, available for `linux/amd64` and
`linux/arm64`. It is also wired as a dev container (`.devcontainer/`), so
VS Code can attach to it directly.

### Conda

```bash
mamba env create -f environment.yml
mamba activate fem-verified
pytest -q
```

### Native

Install FEniCSx 0.9+ for your platform (conda-forge, Spack, or the Ubuntu
PPA), then:

```bash
python3 -m pip install -e ".[plot]"
```

## Usage

```bash
fem-verified list
fem-verified solve --case lshape --order 2 --n 48 --output results
fem-verified converge --case square --orders 1 2 --start 8 --levels 4 \
  --json results/convergence.json --plot docs/convergence.png
```

Sample output:

```
case: square   order: P1   (h = 1/n)
     n          h     dofs      L2 error    rate      H1 error    rate
----------------------------------------------------------------------
     8     0.1250       81    2.1134e-02       —    4.3180e-01       —
    16     0.0625      289    5.3775e-03    1.97    2.1754e-01    0.99
    32     0.0312     1089    1.3504e-03    1.99    1.0898e-01    1.00
    64     0.0156     4225    3.3799e-04    2.00    5.4514e-02    1.00
fitted: L2 1.99 (theory 2)   H1 1.00 (theory 1)
```

`solve` writes a VTX/BP4 file (a directory) that ParaView opens natively,
keeping the P1/P2 representation intact.

## Layout

```
src/fem_verified/
  cases.py        geometry + manufactured-solution registry
  meshes.py       unit square (built-in) and L-shape (Gmsh API)
  poisson.py      variational formulation, solve, exact error norms
  convergence.py  refinement loop and observed rates
  plots.py        log-log error plot with reference slopes
  output.py       VTX/BP4 export for ParaView
  _compat.py      DOLFINx version shims for the Gmsh reader
  cli.py          list / solve / converge
tests/
  test_convergence.py  observed orders must match the theory
  test_meshes.py       geometry sanity (area of the L-shape is 3/4)
  test_output.py       the VTX export writes something
```

## Design notes

- **No facet tags for the boundary.** All exterior facets get homogeneous
  Dirichlet data, so `exterior_facet_indices` is enough. For cases with
  mixed boundary conditions the Gmsh physical groups would come into play.
- **Gmsh is used where it earns its place.** The square uses the built-in
  mesher; the L-shape exercises the Gmsh API and the mesh conversion path.
- **Rates are pairwise.** Each row compares two consecutive refinements,
  `log(e_prev/e) / log(h_prev/h)`, which is the standard observed-order
  estimate. A least-squares slope over all levels is reported as well.
- **Tests encode the theory, not the numbers.** Tolerances are ±0.15, wide
  enough for mesh irregularities, tight enough to catch a wrong formulation.
- **Errors are measured against the symbolic solution.** The error forms
  evaluate the exact `u` at quadrature points (degree `2p + 2`) instead of
  interpolating it into the finite element space. Comparing `u_h` with its
  interpolant would measure a superconvergent quantity and report rates one
  order too high — a mistake that is easy to miss and fatal to the argument.
- **Output is VTX/BP4.** The XDMF writer requires the function degree to
  match the mesh geometry degree, which rules out writing P2 solutions on a
  P1 mesh; VTX has no such restriction and ParaView reads it natively.

## Roadmap

- Transient heat equation with a manufactured time-dependent solution
  (space-time convergence, Crank–Nicolson).
- Singular corner case: re-entrant corner with a known `r^(2/3)` singularity
  and graded meshes, to show where uniform refinement *fails* to reach the
  theoretical rate.
- Small Go/HTTP facade and an embedded interactive plot for
  [vitorpaz.dev](https://vitorpaz.dev).
- MPI scaling smoke test (strong scaling of the direct solve).

## License

MIT
