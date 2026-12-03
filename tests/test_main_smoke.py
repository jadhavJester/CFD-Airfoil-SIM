"""Offscreen smoke tests for the desktop app (main.WindTunnelApp).

Qt is optional: these tests skip when PyQt5/pyvistaqt are not installed, so
``pytest`` still runs on minimal installs. CI installs the full runtime
requirements, so the smoke test runs there and catches import errors and
widget-construction drift in the entry point that the other suites never
touch.
"""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PyQt5")
pytest.importorskip("pyvistaqt")


@pytest.fixture(scope="module")
def app_window():
    from PyQt5.QtWidgets import QApplication

    import main

    app = QApplication.instance() or QApplication([])
    window = main.WindTunnelApp()
    yield window
    window.timer.stop()
    window.close()
    app.quit()


def test_window_builds_with_defaults(app_window):
    assert app_window.windowTitle().startswith("Virtual Wind Tunnel")
    assert app_window.naca_input.text() == "4412"
    assert app_window.aoa_slider.value() == 10
    assert app_window.speed_slider.value() == 20
    assert app_window.aircraft_slider.value() == 100


def test_run_simulation_updates_stats(app_window):
    app_window.run_simulation()
    assert app_window.fluid_solver is not None
    # stats labels are filled from aero_estimates (defaults: 4412, 10 deg, 120 m/s)
    assert app_window.lbl_lift.text() != "0.00 N"
    assert app_window.lbl_drag.text() != "0.00 N"
    assert app_window.lbl_vmax.text() != "0.00 m/s"


def test_update_simulation_steps_solver(app_window):
    app_window.run_simulation()
    app_window.update_simulation()
    assert app_window.fluid_solver.final_vel.shape[1] == 3


def test_run_simulation_invalid_naca_clears_stale_stats(app_window):
    app_window.run_simulation()
    assert app_window.lbl_lift.text() != "0.00 N"
    assert app_window.fluid_solver is not None
    app_window.naca_input.setText("abcd")
    app_window.run_simulation()
    # the rejected input must not leave the previous run's numbers on screen
    assert app_window.fluid_solver is None
    for lbl in (app_window.lbl_vmax, app_window.lbl_press, app_window.lbl_lift,
                app_window.lbl_drag, app_window.lbl_weight, app_window.lbl_thrust):
        assert lbl.text() == "—"
    app_window.naca_input.setText("4412")


def test_slider_moves_update_labels(app_window):
    # the label text is driven by the slider's valueChanged signal, so a
    # dropped connection would leave the displayed value stale
    app_window.aoa_slider.setValue(-5)
    assert app_window.aoa_label.text() == "Angle of Attack: -5°"
    app_window.speed_slider.setValue(42)
    assert app_window.speed_label.text() == "Headwind Speed: 42 m/s"
    app_window.aircraft_slider.setValue(250)
    assert app_window.aircraft_label.text() == "Aircraft Speed: 250 m/s"
    # restore defaults for the other tests sharing this window
    app_window.aoa_slider.setValue(10)
    app_window.speed_slider.setValue(20)
    app_window.aircraft_slider.setValue(100)


def test_update_simulation_before_run_is_noop(app_window):
    # the timer guard: stepping with no solver yet must not crash or
    # create one — the timer only starts after a successful run
    app_window.fluid_solver = None
    app_window.update_simulation()  # must not raise
    assert app_window.fluid_solver is None


def test_update_simulation_twice_replaces_stream_actor(app_window):
    app_window.run_simulation()
    app_window.update_simulation()
    first_actor = app_window.stream_actor
    app_window.update_simulation()
    # the second frame removes the previous streamlines and draws fresh ones
    assert app_window.stream_actor is not first_actor


def test_update_simulation_survives_streamline_failure(app_window, monkeypatch):
    app_window.run_simulation()

    def _boom(*args, **kwargs):
        raise RuntimeError("streamline integration failed")

    monkeypatch.setattr(
        app_window.fluid_solver.vis_grid, "streamlines_from_source", _boom
    )
    app_window.update_simulation()  # must not raise: the frame is skipped
    assert app_window.fluid_solver is not None
