"""Smoke tests for solver.FluidSolver (semi-Lagrangian advection + projection).

PyVista is a heavy optional dependency: these tests skip when it is not
installed, so ``pytest`` still runs on minimal installs instead of aborting
the whole suite at collection. CI installs the full runtime requirements,
so the tests run there.
"""
import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

from solver import FluidSolver


@pytest.fixture(scope="module")
def obstacle():
    # small closed box inside the default domain x[-1.5, 3.5], y[-1.5, 1.5]
    return pv.Box(bounds=(-0.1, 0.3, -0.1, 0.1, -1.0, 1.0))


@pytest.fixture()
def solver(obstacle):
    return FluidSolver(obstacle, nx=40, ny=30)


def test_init_field_shapes(solver):
    assert solver.u.shape == (30, 40)
    assert solver.v.shape == (30, 40)
    assert solver.density.shape == (30, 40)
    assert solver.obstacles.shape == (30, 40)
    assert solver.obstacles.dtype == bool


def test_init_detects_obstacle(solver):
    assert solver.obstacles.any(), "expected some cells flagged inside the box"
    assert not solver.obstacles.all(), "expected free-stream cells outside the box"


def test_advect_zero_velocity_preserves_interior(solver):
    rng = np.random.default_rng(0)
    field = rng.random((30, 40))
    zeros = np.zeros((30, 40))
    out = solver.advect(field, zeros, zeros, order=1)
    inner = np.s_[2:-2, 2:-2]
    free = ~solver.obstacles[inner]
    assert np.allclose(out[inner][free], field[inner][free])


def test_advect_zeroes_obstacle_cells(solver):
    field = np.ones((30, 40))
    zeros = np.zeros((30, 40))
    out = solver.advect(field, zeros, zeros, order=1)
    assert (out[solver.obstacles] == 0).all()


def test_project_zeroes_obstacle_velocity(solver):
    rng = np.random.default_rng(1)
    solver.u[:] = rng.random((30, 40))
    solver.v[:] = rng.random((30, 40))
    solver.project()
    assert (solver.u[solver.obstacles] == 0).all()
    assert (solver.v[solver.obstacles] == 0).all()


def test_project_reduces_divergence(solver):
    rng = np.random.default_rng(1)
    solver.u[:] = rng.random((30, 40))
    solver.v[:] = rng.random((30, 40))

    def mean_abs_divergence():
        h = 1.0 / solver.nx
        div = np.zeros((30, 40))
        div[1:-1, 1:-1] = -0.5 * h * (
            solver.u[1:-1, 2:] - solver.u[1:-1, :-2]
            + solver.v[2:, 1:-1] - solver.v[:-2, 1:-1]
        )
        return np.abs(div[1:-1, 1:-1]).mean()

    before = mean_abs_divergence()
    solver.project()
    assert mean_abs_divergence() < before


def test_step_runs_and_keeps_shapes(solver):
    solver.step(30.0)
    assert solver.u.shape == (30, 40)
    assert solver.v.shape == (30, 40)
    assert solver.density.shape == (30, 40)
    assert solver.final_vel.shape == (30 * 40, 3)
    assert np.isfinite(solver.u).all()
    assert np.isfinite(solver.v).all()


def test_step_decays_density(solver):
    solver.step(30.0)
    peak_after_first = solver.density.max()
    solver.step(30.0)
    assert solver.density.max() <= peak_after_first
    assert (solver.density >= 0).all()


def test_init_falls_back_to_interior_points(obstacle, monkeypatch):
    # old PyVista versions have no select_enclosed_points: the solver must
    # still detect the obstacle through select_interior_points
    def _missing(*args, **kwargs):
        raise AttributeError("select_enclosed_points")

    monkeypatch.setattr(pv.ImageData, "select_enclosed_points", _missing)
    fallback = FluidSolver(obstacle, nx=40, ny=30)
    assert fallback.obstacles.any(), "expected some cells flagged inside the box"
    assert not fallback.obstacles.all(), "expected free-stream cells outside the box"


def test_init_rejects_degenerate_grid(obstacle):
    # nx=1 used to crash with a bare ZeroDivisionError in the spacing math
    with pytest.raises(ValueError, match="nx"):
        FluidSolver(obstacle, nx=1, ny=30)
    with pytest.raises(ValueError, match="ny"):
        FluidSolver(obstacle, nx=40, ny=2)
    with pytest.raises(ValueError, match="nx"):
        FluidSolver(obstacle, nx=40.5, ny=30)


def test_init_rejects_inverted_domain_and_bad_dt(obstacle):
    with pytest.raises(ValueError, match="x_max"):
        FluidSolver(obstacle, nx=40, ny=30, x_min=3.5, x_max=-1.5)
    with pytest.raises(ValueError, match="y_max"):
        FluidSolver(obstacle, nx=40, ny=30, y_min=1.5, y_max=1.5)
    # NaN dt silently poisoned the velocity field on the first step
    with pytest.raises(ValueError, match="dt"):
        FluidSolver(obstacle, nx=40, ny=30, dt=float("nan"))
    with pytest.raises(ValueError, match="dt"):
        FluidSolver(obstacle, nx=40, ny=30, dt=0.0)


def test_step_rejects_negative_or_non_finite_speed(solver):
    # NaN speed poisoned u/v permanently: advection spreads it everywhere
    with pytest.raises(ValueError, match="speed"):
        solver.step(-30.0)
    with pytest.raises(ValueError, match="speed"):
        solver.step(float("nan"))
    with pytest.raises(ValueError, match="speed"):
        solver.step(float("inf"))
    # the rejected steps must not have touched the field
    assert np.isfinite(solver.u).all()
    solver.step(0.0)  # zero speed is a valid still-air step
    assert np.isfinite(solver.u).all()
