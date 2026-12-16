"""App smoke tests (slices 1-3, P8b): offscreen Qt with the replay camera."""

import time

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from digital_thread import dataset
from digital_thread.app import MainWindow
from digital_thread.camera import ReplayCamera
from digital_thread.path_source import PlanSource
from digital_thread.planning.session import Mandrel, PlanSession

STEPS = ["Import", "Plan", "Simulate", "Monitor", "Analyse"]


def _wait(app, condition, timeout_s=60):
    deadline = time.monotonic() + timeout_s
    while not condition():
        if time.monotonic() > deadline:
            raise TimeoutError
        app.processEvents()
        time.sleep(0.01)


@pytest.fixture
def window(cylinder_geometry, tmp_path):
    app = QApplication.instance() or QApplication([])
    run = cylinder_geometry[0]
    store = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    store.setValue("pin_input", "line")  # this computer has no GPIO
    win = MainWindow(ReplayCamera(run.folder, loop=True), store)
    assert win.record.auto_process.isChecked()  # runs are processed in the app
    win.record.auto_process.setChecked(False)  # the tests stop runs of 2-3 frames
    yield app, win, run
    win.close()


def _press(gpio):
    """The pin passes the normally open switch on GPIO27 (with contact chatter)."""
    for _ in range(3):
        gpio.drive_high()
        gpio.drive_low()
    gpio.drive_high()
    time.sleep(0.1)  # well above the debounce, also on a busy machine
    gpio.drive_low()
    time.sleep(0.1)  # well above the debounce, also on a busy machine


def _start_reference(app, win, run, tmp_path, run_id):
    tab = win.record
    win.preview.save_location.setText(str(tmp_path))
    tab.run_id.setText(run_id)
    tab.calibration.setText(str(run.calibration_folder))
    tab.tow_file.setText(str(run.folder / run.tow_file))
    tab.period.setValue(run.nominal_period_s)
    win.show_page(tab)
    tab.reference_button.click()
    return tab


def test_record_tab_records_through_the_gpio_pin(window, gpio, tmp_path):
    app, win, run = window
    win.preview.pin_input.setCurrentIndex(win.preview.pin_input.findData("gpio"))
    tab = _start_reference(app, win, run, tmp_path, "gpio_run")
    _press(gpio)
    _wait(app, tab.record_button.isEnabled)
    tab.record_button.click()
    for _ in range(2):
        _press(gpio)
    _wait(app, lambda: tab.recorder.frame_count == 2)
    time.sleep(0.3)
    app.processEvents()
    assert tab.recorder.frame_count == 2  # chatter gave no extra frames
    tab.stop_button.click()
    recorded = dataset.read_run(tmp_path / "gpio_run")
    assert recorded.camera_settings["pin_input"] == "gpio"
    assert recorded.frames[0].name == "reference"


def test_without_gpio_recording_says_so(cylinder_geometry, no_gpio, tmp_path):
    app = QApplication.instance() or QApplication([])
    run = cylinder_geometry[0]
    store = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    store.setValue("pin_input", "gpio")
    win = MainWindow(ReplayCamera(run.folder, loop=True), store)
    try:
        tab = _start_reference(app, win, run, tmp_path, "no_gpio_run")
        assert "No GPIO27" in tab.status.text()
        assert not tab.record_button.isEnabled() and win.grabber.mode == "free"
    finally:
        win.close()


def test_app_shows_the_tabs_and_a_preview_frame(window):
    app, win, _ = window
    assert win.step_names() == STEPS
    assert win.tab_names() == ["Preview", "Calibration", "Record"]
    win.show_page(win.preview)
    _wait(app, lambda: win.preview.frames > 0)
    assert not win.preview.image.pixmap().isNull()
    assert "Saturated pixels" in win.preview.status.text()


def test_record_tab_records_a_run(window, tmp_path):
    app, win, run = window
    tab = win.record
    win.preview.save_location.setText(str(tmp_path))
    tab.run_id.setText("gui_run")
    tab.calibration.setText(str(run.calibration_folder))
    tab.tow_file.setText(str(run.folder / run.tow_file))
    tab.period.setValue(run.nominal_period_s)
    win.show_page(tab)
    tab.reference_button.click()
    _wait(app, tab.record_button.isEnabled)
    tab.record_button.click()
    _wait(app, lambda: tab.recorder.frame_count >= 2)
    tab.stop_button.click()
    recorded = dataset.read_run(tmp_path / "gui_run")
    assert recorded.frames[0].name == "reference"
    assert len(recorded.frames) >= 3


def test_a_plan_run_refuses_a_step_frame_calibration(window, tmp_path, monkeypatch):
    _, win, run = window
    tab = win.record
    folder = tmp_path / "runs" / "plan_run"  # a project's new run of a plan
    folder.mkdir(parents=True)
    monkeypatch.setattr(tab, "project_runs", lambda: True)
    monkeypatch.setattr(tab, "run_folder", lambda: folder)
    monkeypatch.setattr(tab, "path_source", lambda: PlanSource(tmp_path))
    tab.calibration.setText(str(run.calibration_folder))  # an old (STEP) bundle

    tab.capture_reference()

    assert "calibrate with the project mandrel first" in tab.status.text()
    assert tab.recorder is None and not folder.exists()


def test_results_tab_shows_the_tow_viewer(window, processed_committed):
    _, win, run = window
    out, _ = processed_committed("cylinder")
    win.results.open(run.folder, out)
    assert "Revolution 0" in win.results.viewer.text
    assert win.results.plotter is None  # a tow-file run: no revolution layer


def test_calibration_tab_shows_a_live_view(window):
    app, win, _ = window
    tab = win.calibration
    win.show_page(tab)
    _wait(app, lambda: tab.live_frames > 0)
    assert tab.board_hint.text() == "Board not found"  # cylinder frames: no board
    tab.live.setChecked(False)
    frames = tab.live_frames
    for _ in range(50):  # let further frames arrive
        app.processEvents()
        time.sleep(0.01)
    assert tab.live_frames <= frames + 1  # at most one frame already on its way


def test_without_gpio_the_pin_input_stays_on_the_camera_line(window, no_gpio):
    _, win, _ = window
    choice = win.preview.pin_input
    choice.setCurrentIndex(choice.findData("gpio"))
    assert "No GPIO27" in win.preview.status.text()
    assert choice.currentData() == "line" and win.grabber.pin_input == "line"
    assert win.store.value("pin_input") == "line"


def test_the_pin_input_cannot_change_during_a_recording(window, tmp_path):
    app, win, run = window
    tab = _start_reference(app, win, run, tmp_path, "locked_run")
    choice = win.preview.pin_input
    choice.setCurrentIndex(choice.findData("gpio"))
    assert "stop the recording" in win.preview.status.text()
    assert choice.currentData() == "line" and win.grabber.mode == "hardware"
    tab.stop_button.setEnabled(True)
    tab.stop_button.click()


def test_close_button_closes_the_app(window):
    app, win, _ = window
    win.show()
    win.close_button.click()
    app.processEvents()
    assert not win.isVisible()


def test_close_button_refuses_during_a_recording(window, tmp_path, monkeypatch):
    app, win, run = window
    warnings = []
    monkeypatch.setattr(
        "digital_thread.app.QMessageBox.warning", lambda *a: warnings.append(a[2])
    )
    win.show()
    tab = _start_reference(app, win, run, tmp_path, "close_run")
    _wait(app, tab.active)
    win.close_button.click()
    app.processEvents()
    assert win.isVisible() and "Stop the recording" in warnings[0]
    tab.stop()


class LosingCamera(ReplayCamera):
    """A replay camera that can drop off the USB bus (`gone = True`)."""

    gone = False

    def grab(self, timeout_s=1.0):
        if self.gone:
            raise RuntimeError("Device has been removed from the PC.")
        return super().grab(timeout_s)


@pytest.fixture
def losing_window(cylinder_geometry, tmp_path):
    app = QApplication.instance() or QApplication([])
    run = cylinder_geometry[0]
    store = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    store.setValue("pin_input", "line")  # this computer has no GPIO
    camera = LosingCamera(run.folder, loop=True)
    win = MainWindow(camera, store)
    win.record.auto_process.setChecked(False)
    yield app, win, run, camera
    win.close()


def test_a_lost_camera_shows_a_banner(losing_window):
    app, win, _, camera = losing_window
    camera.gone = True
    _wait(app, lambda: not win.camera_banner.isHidden())
    assert "Camera lost" in win.camera_banner.text()
    assert "Device has been removed" in win.camera_banner.text()


def test_a_lost_camera_ends_the_recording(losing_window, tmp_path):
    app, win, run, camera = losing_window
    tab = _start_reference(app, win, run, tmp_path, "lost_run")
    _wait(app, lambda: tab.recorder.state == "ready")
    tab.record_button.click()
    camera.gone = True
    _wait(app, lambda: not tab.active())
    assert "Camera lost: the recording broke off" in tab.status.text()
    assert tab.recorder.folder.exists()


def _plan_folder(folder):
    """A plan folder with a mandrel (an empty STL suffices) and one recorded run."""
    folder.mkdir()
    (folder / "cylinder.stl").write_text("solid c\nendsolid c\n")
    session = PlanSession(folder)
    session.mandrel = Mandrel(folder / "cylinder.stl", (0, 0, 0), (0, 1, 0))
    session.save()
    session.new_run()
    return folder


def test_the_guided_window_opens_a_plan_folder_and_steps_through(window, tmp_path):
    _, win, _ = window
    assert win.step_names() == STEPS and win.current_step() == "Import"
    assert not win.plan_button.isEnabled()
    assert "plan folder" in win.plan_button.toolTip()
    folder = _plan_folder(tmp_path / "plan")
    win.open_project(folder)
    assert win.ticked() == ["Import", "Monitor"]
    assert win.surface_button.isEnabled()
    assert not win.plan_button.isEnabled()
    assert "start point" in win.plan_button.toolTip()
    assert "plan" in win.program_button.toolTip()
    assert not win.record.reference_button.isEnabled()  # no E1 at touch-down
    assert "plan" in win.record.reference_button.toolTip()
    seen = [win.current_step()]
    for _ in range(4):
        win.next_button.click()
        seen.append(win.current_step())
    assert seen == STEPS and not win.next_button.isEnabled()
    assert win.current_page() is win.results and win.results.runs.count() == 1
    win.back_button.click()
    assert win.current_step() == "Monitor" and win.current_page() is win.preview
    assert win.record.run_folder().parent == folder / "runs"  # runs go to the project
    win.save_project_as(tmp_path / "copy")
    assert (tmp_path / "copy" / "project.json").is_file()
    assert win.session.folder == tmp_path / "copy"


def test_the_guided_pages_plan_simulate_and_write_a_tiny_cylinder(window, tmp_path):
    """The inputs of the session tests' tiny cylinder typed into the pages, input
    errors shown at their field and cell, the plan run with progress; Simulate
    steps through circuits and program moves and writes the program."""
    from test_planning_session import _cylinder

    from digital_thread.app import ERROR_STYLE

    app, win, _ = window
    folder = tmp_path / "part"
    folder.mkdir()
    stl = _cylinder(folder / "cylinder.stl", length=150.0, n=48)
    win.open_project(folder)
    page = win.import_page
    page.mandrel_file.setText(str(stl))
    page.axis_point.setText("0, 0")  # two numbers: shown at the field
    page.build()
    assert page.axis_point.styleSheet() == ERROR_STYLE
    assert "3 numbers" in page.axis_point.toolTip()
    page.axis_point.setText("0, 0, 0")
    page.axis_dir.setText("0, 1, 0")
    page.mesh_size.setValue(5.0)
    page.mu_mandrel.setValue(1.0)
    page.mu_tow.setValue(1.0)
    page.build()
    _wait(app, lambda: not page.busy())
    assert page.axis_point.styleSheet() == ""
    assert "Surface ready" in page.status.text()
    assert "Import" in win.ticked()

    plan = win.plan_page
    win.go_to(1)
    plan.start.setText("50, 75, 0")
    plan.add_ply()
    for column, text in ((1, "95"), (3, "free"), (4, "2")):
        plan.plies.item(0, column).setText(text)
    assert win.plan_button.isEnabled()
    win.plan_button.click()  # alpha 95: the planner's error at its cell
    _wait(app, lambda: not plan.busy())
    assert plan.plies.item(0, 1).toolTip().startswith("winding.json, ply 1: alpha")
    assert not (folder / "plan.npz").exists()
    plan.plies.item(0, 1).setText("30")
    assert plan.plies.item(0, 1).toolTip() == ""
    win.plan_button.click()
    assert plan.busy() and not win.plan_button.isEnabled()
    _wait(app, lambda: not plan.busy())
    assert "Planned" in plan.status.text(), plan.status.text()
    assert "parts laid" in plan.progress_text.text()
    assert (folder / "plan.npz").is_file() and "Plan" in win.ticked()
    assert plan.summary.toPlainText()

    sim = win.simulate_page
    win.go_to(2)
    assert win.simulate_button.isEnabled() and win.program_button.isEnabled()
    win.simulate_button.click()
    assert sim.busy()
    _wait(app, lambda: not sim.busy())
    assert sim.viewer is not None, sim.status.text()
    assert "yaw limit" in sim.summary.toPlainText()
    viewer = sim.viewer
    moves = viewer.n_steps
    assert "program step" in viewer.step_text.GetText(2)
    sim.stepping.setCurrentIndex(sim.stepping.findData("circuits"))
    assert viewer.n_steps == 2  # one ply of two circuits
    viewer.step(0)
    assert "circuit 1 of 2" in viewer.step_text.GetText(2)
    sim.stepping.setCurrentIndex(sim.stepping.findData(sim.MOVES))
    assert viewer.n_steps == moves > 2
    viewer.step(1)
    assert viewer.current == 1
    assert "write the program first" in win.record.reference_button.toolTip()
    win.program_button.click()
    _wait(app, lambda: not sim.busy())
    assert (folder / "winding.src").is_file(), sim.status.text()
    assert "Simulate" in win.ticked()
    assert win.record.reference_button.isEnabled()  # the E1 at touch-down written

    plan.mode.setCurrentIndex(1)  # waypoint mode: a pick fills a new row
    plan.picked((60.0, 20.0, 0.0))
    assert win.session.mode == "waypoints"
    (row,) = win.session.waypoints
    assert abs(row.x - 50.0) < 0.5 and row.y == 20.0
