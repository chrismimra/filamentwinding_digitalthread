"""Guided app (slices 1-3, notebook 02 P8b): planning and monitoring in one window.

Command: `uv run python -m digital_thread.app [--project <plan folder>]
[--replay <run folder>]`
A step bar guides through Import, Plan, Simulate, Monitor and Analyse; the project
is a plan folder (`PlanSession`), opened and saved from the File menu. Monitor holds
the Preview, Calibration and Record tabs, Analyse the Results of the project's runs.
The app runs on the workstation: local camera, the pin on the camera's input line,
runs recorded into the project's `runs/` and processed in the app. With `--replay`,
a replay camera serves the frames of a (synthetic) run instead of the Basler camera.
The capture role of section 8 (`MainWindow(share=...)`: runs recorded into a local
spool, copied to the shared folder and processed by the processing station) stays
in the code, unused by `main`. The tabs are thin; the logic sits in the camera,
preview, calibration, recorder, process, viewer and planning session modules.
"""

import argparse
import functools
import inspect
import re
import shutil
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QSettings, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from digital_thread import (
    calibration,
    conversion,
    dataset,
    preview,
    process,
    stations,
)
from digital_thread.camera import BaslerCamera, ReplayCamera
from digital_thread.path_source import (
    NoPathSource,
    PlanSource,
    TowFileSource,
    check_frame,
)
from digital_thread.pin import GpioPin
from digital_thread.recorder import Recorder, RecordSettings
from digital_thread.viewer import TowViewer

TOUCH_FONT = 14
MIRROR_INTERVAL_S = 0.5  # how often new files are copied to the shared folder
RESULTS_REFRESH_MS = 2000  # how often the Results tab reads the run states
JOB_POLL_MS = 500  # how often the Calibration tab checks a pending job
BANNER_REFRESH_MS = 500  # how often the offline banner is updated
PIN_INPUTS = {"gpio": "Pi GPIO27", "line": "Camera input line"}  # section 3
PREVIEW_WIDTH = 1024  # displayed width of camera images (super-pixel image halved)
STEPS = ("Import", "Plan", "Simulate", "Monitor", "Analyse")  # the step bar (P8b)
TICK = "\u2713 "  # before the name of a step whose outputs exist
NO_PROJECT = ["a plan folder (File > Open)"]
ERROR_STYLE = "border: 2px solid #c62828;"  # a field with an input error
ERROR_COLOUR = "#ffcdd2"  # a table cell with an input error
PLY_HEADERS = ["type", "angle (deg)", "priority", "landing", "circuits", "hoop range"]
WAYPOINT_HEADERS = ["X", "Y", "Z", "turnaround", "wraps"]


def touch_button(text):
    button = QPushButton(text)
    button.setMinimumHeight(64)
    return button


def spin(value, low, high, decimals=2, suffix=""):
    box = QDoubleSpinBox()
    box.setRange(low, high)
    box.setDecimals(decimals)
    box.setValue(value)
    box.setSuffix(suffix)
    box.setMinimumHeight(48)
    return box


def path_field(dialog, directory=True, file_filter=""):
    """Line edit with a Browse button; returns (widget, line edit)."""
    edit = QLineEdit()
    edit.setMinimumHeight(48)
    button = QPushButton("Browse")
    button.setMinimumHeight(48)

    def browse():
        if directory:
            chosen = QFileDialog.getExistingDirectory(None, dialog, edit.text())
        else:
            chosen, _ = QFileDialog.getOpenFileName(
                None, dialog, edit.text(), file_filter
            )
        if chosen:
            edit.setText(chosen)

    button.clicked.connect(browse)
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(edit)
    layout.addWidget(button)
    return row, edit


def to_pixmap(gray, colour=None):
    """8-bit grey image (+ optional RGB overlay mask -> colour) as a scaled pixmap."""
    rgb = np.repeat(np.asarray(gray, dtype=np.uint8)[..., None], 3, axis=2)
    for mask, value in colour or []:
        rgb[mask] = value
    rgb = np.ascontiguousarray(rgb)
    h, w, _ = rgb.shape
    image = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(image).scaledToWidth(
        PREVIEW_WIDTH, Qt.TransformationMode.SmoothTransformation
    )


def reported(method):
    """Run a tab step; an error is shown in the tab's status line, not raised."""

    takes = len(inspect.signature(method).parameters) - 1  # without self

    @functools.wraps(method)
    def step(self, *args):  # Qt may append a `checked` argument
        try:
            return method(self, *args[:takes])
        except (ValueError, OSError, RuntimeError) as error:
            self.status.setText(f"Error: {error}")

    return step


class Grabber(QThread):
    """Grabs frames in a worker thread and hands them to the GUI as signals.

    Each frame carries the trigger generation it was grabbed in; frames from
    before a trigger switch are dropped by the GUI (`current`). In free run a
    new frame is only emitted once the GUI has handled the previous one
    (`handled`), so a slow GUI never builds up a queue; triggered frames are
    never skipped.
    """

    frame = Signal(object, float, int)
    lost = Signal(str)  # the camera is gone (USB unplugged, no power)

    def __init__(self, camera, pin_input="gpio"):
        super().__init__()
        self.camera = camera
        self.lock = threading.Lock()  # camera calls from GUI and worker thread
        self.mode = "free"
        self.pin_input = pin_input  # a key of PIN_INPUTS
        self.generation = 0
        self._pending = threading.Event()  # a free-run frame awaits the GUI
        self._running = True
        self._gpio = None  # the GPIO pin while triggered through it
        self.trigger_errors = 0  # pin pulses the camera could not take
        self.lost_message = None  # why the camera was lost, once it is

    def run(self):
        while self._running:
            with self.lock:
                try:
                    grab = self.camera.grab(timeout_s=0.2)
                except Exception as error:  # noqa: BLE001 (pylon errors: the camera is gone)
                    self.lost_message = str(error)
                    self._running = False
                    self.lost.emit(self.lost_message)
                    return
                generation, mode = self.generation, self.mode
            if grab is None:
                self.msleep(20)
            elif mode != "free" or not self._pending.is_set():
                if mode == "free":
                    self._pending.set()
                self.frame.emit(*grab, generation)

    def handled(self):
        self._pending.clear()

    def current(self, generation):
        return generation == self.generation

    def set_trigger(self, mode):
        """ "free" (Preview) or "hardware" (one frame per pin pulse). The pin
        reaches the camera through its input line, or through GPIO27 of the
        Pi and a software trigger (`pin_input`)."""
        with self.lock:
            if mode == self.mode or self.lost_message:
                return  # keep frames already on their way; or no camera left
            gpio = mode == "hardware" and self.pin_input == "gpio"
            self._close_gpio()  # no pulse reaches a camera being reconfigured
            self.camera.set_trigger("software" if gpio else mode)
            if gpio:
                try:
                    self._gpio = GpioPin(self._fire)
                except RuntimeError:  # no GPIO: back to the previous mode
                    self.camera.set_trigger(self.mode)
                    raise
                self.trigger_errors = 0
            self.mode = mode
            self.generation += 1
            self._pending.clear()

    def set_pin_input(self, pin_input):
        """Only between recordings; GPIO27 is checked right away."""
        if self.mode == "hardware":
            raise RuntimeError("stop the recording or marker capture first")
        if pin_input == "gpio":
            GpioPin(lambda: None).close()  # raises without GPIO
        self.pin_input = pin_input

    def _fire(self):
        """A GPIO pin pulse (gpiozero's thread). Not under the lock: the grab
        loop holds it while waiting for this very frame."""
        try:
            self.camera.software_trigger()
        except Exception:  # noqa: BLE001 (thread boundary: counted, shown at Stop)
            self.trigger_errors += 1

    def _close_gpio(self):
        if self._gpio is not None:
            self._gpio.close()
            self._gpio = None

    def stop(self):
        self._running = False
        self.wait(10000)
        self._close_gpio()


class PreviewTab(QWidget):
    """Live S0 with saturation warning (red) and focus aid (green edges)."""

    def __init__(self, window):
        super().__init__()
        self.window = window
        settings = window.camera.settings()
        self.image = QLabel("No frame yet")
        self.image.setMinimumSize(PREVIEW_WIDTH, 750)
        self.status = QLabel()
        self.exposure = spin(settings.get("exposure_us", 2000), 20, 1e6, 0, " µs")
        self.gain = spin(settings.get("gain_db", 0.0), 0, 24, 1, " dB")
        self.show_edges = QCheckBox("Focus aid")
        self.show_edges.setMinimumHeight(48)
        self.exposure.valueChanged.connect(window.set_exposure)
        self.gain.valueChanged.connect(window.set_gain)
        save_row, self.save_location = path_field("Save location of run folders")
        self.save_location.setText(
            window.store.value("save_location", str(Path.home()))
        )
        if window.share is not None:  # capture role: runs go to the local spool
            self.save_location.setText(str(window.spool))
            save_row.setEnabled(False)
        self.save_location.textChanged.connect(
            lambda text: window.store.setValue("save_location", text)
        )
        self.pin_input = QComboBox()
        self.pin_input.setMinimumHeight(48)
        for key, text in PIN_INPUTS.items():
            self.pin_input.addItem(text, key)
        self.pin_input.setCurrentIndex(
            self.pin_input.findData(
                window.store.value(
                    "pin_input", "gpio" if window.share is not None else "line"
                )
            )
        )
        self.pin_input.currentIndexChanged.connect(self.choose_pin_input)
        form = QFormLayout()
        form.addRow("Exposure", self.exposure)
        form.addRow("Gain", self.gain)
        form.addRow("Pin input", self.pin_input)
        form.addRow("Save location", save_row)
        form.addRow(self.show_edges)
        form.addRow(self.status)
        layout = QHBoxLayout(self)
        layout.addWidget(self.image, stretch=3)
        side = QWidget()
        side.setLayout(form)
        layout.addWidget(side, stretch=1)
        self.frames = 0

    def choose_pin_input(self, _index=None):
        key = self.pin_input.currentData()
        grabber = self.window.grabber
        try:
            grabber.set_pin_input(key)
        except RuntimeError as error:
            self.pin_input.blockSignals(True)  # back to the pin input in use
            self.pin_input.setCurrentIndex(self.pin_input.findData(grabber.pin_input))
            self.pin_input.blockSignals(False)
            self.status.setText(f"Error: {error}")
            return
        self.window.store.setValue("pin_input", key)
        self.status.setText(f"Pin input: {PIN_INPUTS[key]}")

    def show_frame(self, raw):
        s0 = conversion.convert(raw, self.window.camera.polar_pattern).s0
        mask, count = preview.saturation(raw)
        value, edges = preview.focus(s0)
        overlays = [(mask, (255, 0, 0))]
        if self.show_edges.isChecked():
            overlays.insert(0, (edges, (0, 255, 0)))
        self.image.setPixmap(to_pixmap(calibration.to_uint8(s0), overlays))
        warning = "  SATURATED" if count else ""
        self.status.setText(f"Saturated pixels: {count}{warning}\nFocus: {value:.0f}")
        self.frames += 1


# Guidance for the 12 board positions of the intrinsic calibration.
BOARD_POSITIONS = [
    "board facing the camera, filling most of the image (baseline)",
    "tilted left (about 30°); part of the board may leave the image",
    "tilted right",
    "tilted up",
    "tilted down",
    "rotated about 20° in the image, tilted",
    "closer to the camera, tilted",
]


def vector_fields(values):
    """Three spin boxes (x, y, z) in one row."""
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    boxes = [spin(v, -1e5, 1e5, 1) for v in values]
    for box in boxes:
        layout.addWidget(box)
    return row, boxes


class CalibrationTab(QWidget):
    """Intrinsic optics (12 board images) and position (markers at the pin pulse).

    Images come from the camera (Capture buttons) or from a folder of 8-bit S0
    PNGs (board_*.png, markers_*.png). The crop polygon is drawn by clicking on
    the marker image; the bundle is written with pin phase 0.
    """

    def __init__(self, window):
        super().__init__()
        self.window = window
        self.session = calibration.Session()
        self._capture = None  # "board" (next frame) or "markers" (next 5 pulses)
        self._shown = None  # kind of the image on the canvas
        self._job = None  # capture role: (kind, folder) of the pending job
        self.job_timer = QTimer(self)
        self.job_timer.timeout.connect(self.poll_job)

        self.board_button = touch_button("Capture board image")
        self.board_button.clicked.connect(lambda: self._start_capture("board"))
        self.board_button.setToolTip(f"First position: {BOARD_POSITIONS[0]}")
        self.optics_button = touch_button("Calibrate optics")
        self.optics_button.clicked.connect(self.calibrate_optics)
        images_row, self.image_folder = path_field("Folder with calibration images")
        load_images = touch_button("Load images from folder")
        load_images.clicked.connect(lambda: self.load_images(self.image_folder.text()))

        mandrel_row, self.mandrel = path_field("STEP file or calibration bundle", False)
        self.mandrel.setPlaceholderText("Empty: the project's mandrel (cell frame)")
        self.load_mandrel_button = touch_button("Load mandrel")
        self.load_mandrel_button.clicked.connect(self.load_mandrel)
        axis_point_row, self.axis_point = vector_fields((0, 0, 0))
        axis_dir_row, self.axis_dir = vector_fields((0, 1, 0))
        table_row, self.marker_table = path_field("Marker table", False, "CSV (*.csv)")
        self.marker_size = spin(30.0, 1, 500, 1, " mm")
        camera_row, self.camera_position = vector_fields((0, 0, -700))
        self.markers_button = touch_button("Capture markers at the pin (5 revolutions)")
        self.markers_button.clicked.connect(lambda: self._start_capture("markers"))
        self.position_button = touch_button("Solve position")
        self.position_button.clicked.connect(self.solve_position)
        self.touch_down = spin(0.0, -360, 360, 1, " °")
        clear_polygon = QPushButton("Clear crop polygon")
        clear_polygon.setMinimumHeight(48)
        clear_polygon.clicked.connect(self.clear_polygon)
        bundle_row, self.bundle_folder = path_field("Calibration bundle folder")
        if window.share is not None:
            self.bundle_folder.setText(
                str(
                    window.share
                    / stations.CALIBRATIONS
                    / f"bundle_{datetime.now():%Y%m%d}"
                )
            )
        self.save_button = touch_button("Save calibration bundle")
        self.save_button.clicked.connect(self.save)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.live = QCheckBox("Live view")
        self.live.setMinimumHeight(48)
        self.live.setChecked(True)
        self.board_hint = QLabel()
        self.live_frames = 0

        form = QFormLayout()
        form.addRow(QLabel("<b>A) Intrinsic optics</b>"))
        form.addRow(self.live, self.board_hint)
        form.addRow(self.board_button)
        form.addRow("Image folder", images_row)
        form.addRow(load_images)
        form.addRow(self.optics_button)
        form.addRow(QLabel("<b>B) Position</b>"))
        form.addRow("Mandrel", mandrel_row)
        form.addRow("Axis point", axis_point_row)
        form.addRow("Axis direction", axis_dir_row)
        form.addRow(self.load_mandrel_button)
        form.addRow("Marker table", table_row)
        form.addRow("Marker size", self.marker_size)
        form.addRow("Camera position", camera_row)
        form.addRow(self.markers_button)
        form.addRow(self.position_button)
        form.addRow("Touch-down angle", self.touch_down)
        form.addRow(clear_polygon)
        form.addRow("Bundle folder", bundle_row)
        form.addRow(self.save_button)
        form.addRow(self.status)
        side = QWidget()
        side.setLayout(form)

        self.figure = Figure(figsize=(10, 7.5))
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.ax = self.figure.add_axes((0, 0, 1, 1))
        self.ax.axis("off")
        self.canvas.mpl_connect("button_press_event", self._click)
        layout = QHBoxLayout(self)
        layout.addWidget(side, stretch=1)
        layout.addWidget(self.canvas, stretch=2)

    # Images
    @reported
    def _start_capture(self, kind):
        if kind == "markers":
            self.window.set_trigger("hardware")  # fails here without the pin input
            self.session.marker_images = []
            self.status.setText("Waiting for 5 pin pulses ...")
        self._capture = kind

    def on_frame(self, raw, timestamp_s):
        showing = self.window.current_page() is self and self.live.isChecked()
        if self._capture is None and not showing:
            return
        s0 = conversion.convert(raw, self.window.camera.polar_pattern).s0
        image = calibration.to_uint8(s0)
        if self._capture is None:
            self.show_live(image)
            return
        if self._capture == "board":
            self.session.board_images.append(image)
            self._capture = None
            n = len(self.session.board_images)
            text = f"Board images: {n}/{calibration.INTRINSIC_IMAGES}"
            if n < len(BOARD_POSITIONS):
                text += f"\nNext: {BOARD_POSITIONS[n]}"
            self.status.setText(text)
            if not self.live.isChecked():
                self.show_image(image, "board")
            return
        self.session.marker_images.append(image)
        n = len(self.session.marker_images)
        self.status.setText(f"Marker images: {n}/{calibration.POSITION_IMAGES}")
        if n == calibration.POSITION_IMAGES:
            self._capture = None
            self.window.release_trigger()
        self.live.setChecked(False)  # keep the marker image for the crop polygon
        self.show_image(image, "markers")

    def show_live(self, image):
        """Live camera image (half resolution) with the board corners if found."""
        corners = calibration.find_board(image)
        h, w = image.shape
        if self._shown != "live":
            self._shown = "live"
            self.ax.clear()
            self.ax.axis("off")
            self._live_image = self.ax.imshow(
                image[::2, ::2],
                cmap="gray",
                vmin=0,
                vmax=255,
                extent=(-0.5, w - 0.5, h - 0.5, -0.5),
            )
            (self._live_corners,) = self.ax.plot([], [], "o", color="lime", ms=4)
        else:
            self._live_image.set_data(image[::2, ::2])
        xy = corners if corners is not None else np.empty((0, 2))
        self._live_corners.set_data(xy[:, 0], xy[:, 1])
        n = len(self.session.board_images)
        self.board_hint.setText(
            f"Board found ({n}/{calibration.INTRINSIC_IMAGES} captured)"
            if corners is not None
            else "Board not found"
        )
        self.live_frames += 1
        self.canvas.draw_idle()

    def capturing(self):
        """True while marker images are taken at the pin pulse."""
        return self._capture == "markers"

    @reported
    def load_images(self, folder):
        folder = Path(folder)
        self.session.board_images = [
            dataset.read_image(f) for f in sorted(folder.glob("board_*.png"))
        ]
        self.session.marker_images = [
            dataset.read_image(f) for f in sorted(folder.glob("markers_*.png"))
        ]
        self.status.setText(
            f"Loaded {len(self.session.board_images)} board and "
            f"{len(self.session.marker_images)} marker images"
        )
        if self.session.marker_images:
            self.live.setChecked(False)
            self.show_image(self.session.marker_images[0], "markers")

    def show_image(self, image, kind):
        """Show a board or marker image; the crop polygon is drawn on the latter."""
        self._shown = kind
        self.ax.clear()
        self.ax.axis("off")
        self.ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        self._draw_polygon()

    # Steps
    @reported
    def calibrate_optics(self):
        if self.window.share is not None:
            if not self.session.board_images:
                raise ValueError("capture or load the board images first")
            self._submit(
                "optics",
                stations.submit_optics(self.window.share, self.session.board_images),
            )
            return
        self._show_optics(self.session.calibrate_optics())

    def _show_optics(self, result):
        text = (
            f"Optics from {result.used} images: f = {result.K[0, 0]:.1f} px, "
            f"principal point ({result.K[0, 2]:.1f}, {result.K[1, 2]:.1f}), "
            f"k1 = {result.distortion[0]:.4f}, k2 = {result.distortion[1]:.4f}, "
            f"reprojection error {result.rms_px:.2f} px"
        )
        if result.focal_from_lens:
            text += (
                f"\nf is the nominal {calibration.LENS_FOCAL_MM:g} mm of the lens: "
                "add tilted images to fit it"
            )
        elif result.centre_fixed:
            text += (
                "\nPrincipal point fixed at the image centre (fewer than "
                f"{calibration.FREE_CENTRE_IMAGES} images)"
            )
        self.status.setText(text)

    def _submit(self, kind, folder):
        """Capture role: a calibration job, solved on the processing station."""
        self._job = (kind, folder)
        self.status.setText("Solving on the processing station ...")
        self.job_timer.start(JOB_POLL_MS)

    @reported
    def poll_job(self):
        """Capture role: show the result once the processing station is done."""
        if self._job is None:
            return
        kind, folder = self._job
        state = stations.job_state(folder)
        if state not in stations.FINISHED:
            return
        self._job = None
        self.job_timer.stop()
        if state == "failed":
            message = stations.read_json(folder / stations.STATUS_FILE)["message"]
            self.status.setText(f"Failed on the processing station: {message}")
        elif kind == "optics":
            self.session.intrinsics = stations.read_optics(folder)
            self._show_optics(self.session.intrinsics)
        else:
            stations.read_position(folder, self.session)
            self._show_position()

    @reported
    def load_mandrel(self):
        """The project's cell-frame mandrel when the field is empty and the open
        project has one; else the STEP file or bundle of the field."""
        project = self.window.session
        if not self.mandrel.text().strip() and project is not None:
            self.session.load_mandrel(*project.calibration_mandrel())
            self._show_axis()
            self.status.setText(
                f"Project mandrel (cell frame): {len(self.session.mesh[1])} triangles"
            )
            return
        source = Path(self.mandrel.text())
        if source.is_dir():  # an existing bundle: its mesh and axis
            self.session.load_mandrel(source)
            self._show_axis()
        elif self.window.share is not None:  # gmsh runs on the processing station
            if not source.is_file():
                raise ValueError(f"{source} is not a file")
            self.status.setText("The mesh is made on the processing station.")
            return
        else:
            point = [box.value() for box in self.axis_point]
            direction = [box.value() for box in self.axis_dir]
            self.session.load_mandrel(source, point, direction)
        self.status.setText(f"Mesh: {len(self.session.mesh[1])} triangles")

    def _show_axis(self):
        for box, v in zip(self.axis_point, self.session.axis_point, strict=True):
            box.setValue(v)
        for box, v in zip(self.axis_dir, self.session.axis_dir, strict=True):
            box.setValue(v)

    @reported
    def solve_position(self):
        session = self.session
        session.marker_table = Path(self.marker_table.text())
        session.marker_size_mm = self.marker_size.value()
        if self.window.share is not None:
            self._submit(
                "position",
                stations.submit_position(
                    self.window.share,
                    session,
                    self.mandrel.text(),
                    [box.value() for box in self.axis_point],
                    [box.value() for box in self.axis_dir],
                ),
            )
            return
        session.solve_position()
        self._show_position()

    def _show_position(self):
        session, pose = self.session, self.session.pose
        lines = []
        off = session.markers_off_mesh()
        if off:
            lines.append(f"Not on the mesh (ignored): markers {off}")
        errors = ", ".join(f"{i}: {e:.2f}" for i, e in pose.marker_errors_px.items())
        lines.append(f"Reprojection error per marker [px]: {errors}")
        centre = ", ".join(f"{c:.1f}" for c in pose.centre)
        lines.append(f"Camera position: ({centre}) mm")
        entered = [box.value() for box in self.camera_position]
        mismatch = calibration.position_mismatch(pose, entered)
        if mismatch is not None:
            lines.append(f"WARNING: {mismatch:.0f} mm from the entered position")
        guide = session.body_angle_guide()
        lines.append(
            f"Camera direction (body angle): {guide:.1f}°. This is not the "
            "touch-down angle; with the camera opposite the touch-down point, "
            f"touch-down is about {(guide + 180.0) % 360.0:.0f}°."
        )
        self.status.setText("\n".join(lines))

    # Crop polygon
    def _click(self, event):
        if event.inaxes is not self.ax or event.xdata is None:
            return
        if self._shown != "markers":  # the polygon belongs on the empty mandrel
            self.status.setText("Draw the crop polygon on a marker image.")
            return
        vertex = np.array([[event.xdata, event.ydata]])
        polygon = self.session.crop_polygon
        self.session.crop_polygon = (
            vertex if polygon is None else np.vstack([polygon, vertex])
        )
        self._draw_polygon()

    def clear_polygon(self):
        self.session.crop_polygon = None
        if self.session.marker_images:
            self.live.setChecked(False)
            self.show_image(self.session.marker_images[0], "markers")

    def _draw_polygon(self):
        """One closed outline of the crop polygon, replaced at every tap."""
        for line in self.ax.lines:
            if line.get_gid() == "crop polygon":
                line.remove()
        polygon = self.session.crop_polygon
        if polygon is not None:
            closed = np.vstack([polygon, polygon[:1]])
            self.ax.plot(
                closed[:, 0], closed[:, 1], "-o", color="tab:orange", gid="crop polygon"
            )
        self.canvas.draw_idle()

    @reported
    def save(self):
        self.session.touch_down_deg = self.touch_down.value()
        folder = Path(self.bundle_folder.text())
        self.session.save(folder)
        text = f"Calibration bundle written to {folder}"
        gap = calibration.touch_down_warning(
            self.session.touch_down_deg, self.session.body_angle_guide()
        )
        if gap is not None:
            text += (
                f"\nWARNING: touch-down is only {gap:.0f}° from the camera direction; "
                "tows may be assigned to the wrong revolution. Check the angle."
            )
        if self.window.share is not None:  # a local copy, so recording needs no share
            local = self.window.spool.parent / stations.CALIBRATIONS / folder.name
            self.session.save(local)
            self.window.record.calibration.setText(str(local))
            text += f"\nLocal copy for recording: {local}"
        self.status.setText(text)


class RecordTab(QWidget):
    """Capture reference, Record, Stop; frames go to the recorder."""

    def __init__(self, window):
        super().__init__()
        self.window = window
        self.recorder = None
        store = window.store
        self.run_id = QLineEdit()
        self.run_id.setMinimumHeight(48)
        cal_row, self.calibration = path_field("Calibration bundle")
        self.calibration.setText(store.value("calibration", ""))
        tow_row, self.tow_file = path_field("Tow file", False, "CSV (*.csv)")
        self.tow_file.setText(store.value("tow_file", ""))
        self.tow_width = spin(6.35, 0.1, 100, 2, " mm")
        self.period = spin(float(store.value("period", 12.0)), 0.1, 3600, 2, " s")
        self.dolp = spin(dataset.Processing().dolp_threshold, 0, 1, 2)
        self.incidence = spin(20.0, 0, 89, 1, " °")
        self.auto_process = QCheckBox("Process the run after Stop")
        self.auto_process.setMinimumHeight(48)
        self.auto_process.setChecked(True)  # runs are processed in the app (P8b)
        self.auto_process.setVisible(window.share is None)  # capture role: always
        self.reference_button = touch_button("Capture reference")
        self.record_button = touch_button("Record")
        self.stop_button = touch_button("Stop")
        self.record_button.setEnabled(False)
        self.stop_button.setEnabled(False)
        self.reference_button.clicked.connect(self.capture_reference)
        self.record_button.clicked.connect(self.record)
        self.stop_button.clicked.connect(self.stop)
        self.status = QLabel("Idle")
        self.last = QLabel()
        form = QFormLayout()
        form.addRow("Run ID", self.run_id)
        form.addRow("Calibration bundle", cal_row)
        form.addRow("Tow file", tow_row)
        form.addRow("Tow width", self.tow_width)
        form.addRow("Nominal period", self.period)
        form.addRow("DoLP threshold", self.dolp)
        form.addRow("Incidence limit", self.incidence)
        form.addRow(self.auto_process)
        buttons = QHBoxLayout()
        for button in (self.reference_button, self.record_button, self.stop_button):
            buttons.addWidget(button)
        left = QVBoxLayout()
        left.addLayout(form)
        left.addLayout(buttons)
        left.addWidget(self.status)
        left.addStretch()
        layout = QHBoxLayout(self)
        layout.addLayout(left, stretch=1)
        layout.addWidget(self.last, stretch=2)

    def active(self):
        """True from Capture reference until Stop (the pin trigger is needed)."""
        return self.recorder is not None and self.recorder.state in (
            "reference",
            "ready",
            "recording",
        )

    def project_runs(self):
        """True when runs go to the open project's `runs/` (no capture role)."""
        return self.window.session is not None and self.window.share is None

    def run_folder(self):
        """The folder of the next run; with a project a new, empty `runs/<date-time>/`
        folder of the plan folder (its name becomes the run ID)."""
        if self.project_runs():
            folder = self.window.session.new_run()
            self.run_id.setText(folder.name)
            return folder
        run_id = self.run_id.text() or datetime.now().strftime("run_%Y%m%d_%H%M%S")
        self.run_id.setText(run_id)
        return Path(self.window.preview.save_location.text()) / run_id

    def path_source(self):
        """The project's plan with its current E1, else the tow file (if any)."""
        plan = self.window.session.plan_source() if self.project_runs() else None
        if plan is not None:
            return plan
        if self.tow_file.text():
            return TowFileSource(Path(self.tow_file.text()))
        return NoPathSource()

    @reported
    def capture_reference(self):
        cal_folder = Path(self.calibration.text())
        cal = dataset.read_calibration(cal_folder)
        folder = self.run_folder()
        try:
            self._start(folder, cal_folder, cal)
        except Exception:
            if self.project_runs() and not (folder / "run.json").exists():
                shutil.rmtree(folder)  # no empty run left in the project
            raise

    def _start(self, folder, cal_folder, cal):
        shared = self.window.shared_run(folder.name)
        exists = folder.exists() and not self.project_runs()
        if exists or (shared is not None and shared.exists()):
            QMessageBox.warning(
                self, "Run exists", f"{folder} exists; change the run ID."
            )
            return
        store = self.window.store
        store.setValue("calibration", str(cal_folder))
        store.setValue("tow_file", self.tow_file.text())
        store.setValue("period", self.period.value())
        source = self.path_source()
        check_frame(source, cal)
        settings = RecordSettings(
            run_id=self.run_id.text(),
            calibration_folder=cal_folder,
            tow_width_mm=self.tow_width.value(),
            nominal_period_s=self.period.value(),
            processing=dataset.Processing(self.dolp.value(), self.incidence.value()),
            path_source=source,
        )
        camera = self.window.camera
        self.recorder = Recorder(
            folder,
            settings,
            cal,
            camera.polar_pattern,
            {**camera.settings(), "pin_input": self.window.grabber.pin_input},
        )
        self.window.set_trigger("hardware")
        self.recorder.capture_reference()
        self.window.mirror(folder)
        self.status.setText("Waiting for the next pin pulse (reference) ...")
        self.window.update_steps()

    @reported
    def record(self):
        self.recorder.start()
        self.record_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.status.setText("Recording: 0 frames")

    def stop(self):
        self.recorder.stop()
        self.stop_button.setEnabled(False)
        self.window.release_trigger()
        run = self.recorder.run
        text = f"Stopped: {self.recorder.frame_count} frames in {self.recorder.folder}"
        if run.missed_revolutions:
            text += f"\nMissed revolutions: {run.missed_revolutions}"
        failed = self.window.grabber.trigger_errors
        if failed:
            text += f"\nPin pulses the camera could not take: {failed}"
        if self.window.share is not None:
            self.window.hand_over(self.recorder.folder)
            text += "\nCopying to the processing station ..."
        elif self.auto_process.isChecked():
            self.window.process(self.recorder.folder)
        self.status.setText(text)

    def on_frame(self, raw, timestamp_s):
        if self.recorder is None:
            return
        name = self.recorder.on_frame(raw, timestamp_s)
        if name is None:
            return
        if name == "reference":
            self.record_button.setEnabled(True)
            self.status.setText("Reference captured. Press Record.")
        else:
            run = self.recorder.run
            missed = (
                f", missed {run.missed_revolutions}" if run.missed_revolutions else ""
            )
            self.status.setText(
                f"Recording: {self.recorder.frame_count} frames{missed}"
            )
        s0 = conversion.convert(raw, self.window.camera.polar_pattern).s0
        self.last.setPixmap(to_pixmap(calibration.to_uint8(s0)))


class ResultsTab(QWidget):
    """The tow viewer of a processed run, embedded in a Qt canvas, and the list of
    runs: the project's runs, or with the capture role the runs in the shared
    folder with their state."""

    def __init__(self, window):
        super().__init__()
        self.window = window
        run_row, self.run_folder = path_field("Processed run folder")
        open_button = touch_button("Open")
        open_button.clicked.connect(lambda: self.open(self.run_folder.text()))
        top = QHBoxLayout()
        top.addWidget(run_row, stretch=1)
        top.addWidget(open_button)
        self.figure = Figure(figsize=(14, 8))
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.viewer = None
        self.runs = QListWidget()
        self.runs.setMaximumWidth(360)
        self.runs.itemClicked.connect(self.open_item)
        self._states = {}
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.plotter = None  # the planned path by revolution (plan runs)
        view = QVBoxLayout()
        view.addLayout(top)
        view.addWidget(self.status)
        self.view = QHBoxLayout()
        self.view.addWidget(self.canvas, stretch=2)
        view.addLayout(self.view, stretch=1)
        layout = QHBoxLayout(self)
        layout.addWidget(self.runs)
        layout.addLayout(view, stretch=1)
        if window.share is not None:
            self.timer = QTimer(self)
            self.timer.timeout.connect(self.refresh)
            self.timer.start(RESULTS_REFRESH_MS)

    def states(self):
        """Run ID -> job state, as last read from the shared folder."""
        return dict(self._states)

    @reported
    def refresh(self):
        """Show the run states last read by the mirror thread (the GUI never
        reads the share itself); open a run of this session once it is done."""
        runs = self.window.mirror_thread.runs
        old = self._states
        self._states = {run["name"]: run["state"] for run in runs}
        self.runs.clear()
        for run in runs:
            self.runs.addItem(stations.run_text(run))
        for name, state in self._states.items():
            fresh = state == "done" and old.get(name, "") != "done"
            if fresh and name in self.window.recorded_here:
                self.open(self.window.shared_run(name))
                self.window.show_page(self)

    def list_project_runs(self, session):
        """The run folders of the project (None: no project), newest first."""
        if self.window.share is not None:
            return
        self.runs.clear()
        for folder in reversed(session.runs() if session is not None else []):
            processed = session.processed(folder)
            self.runs.addItem(f"{folder.name}: {'done' if processed else 'recorded'}")

    @reported
    def open_item(self, item):
        name = item.text().split(": ")[0]
        if self.window.share is None:
            self.open(self.window.session.folder / "runs" / name)
        elif self._states.get(name) == "done":
            self.open(self.window.shared_run(name))

    def open(self, run_folder, out_folder=None):
        self.run_folder.setText(str(run_folder))
        self.status.clear()
        self.figure.clear()
        self.viewer = TowViewer(run_folder, out_folder, fig=self.figure)
        self.canvas.draw_idle()
        self.show_revolutions()

    def show_revolutions(self):
        """A plan run's planned path coloured by revolution beside the tow viewer;
        hidden for a run without a plan (a tow-file run)."""
        run, cal = self.viewer.run, self.viewer.cal
        if not isinstance(run.path_source, PlanSource):
            if self.plotter is not None:
                self.plotter.hide()
            return
        from pyvistaqt import QtInteractor

        from digital_thread.planning.viewer_layers import add_revolutions

        if self.plotter is None:
            self.plotter = QtInteractor(self)
            self.view.addWidget(self.plotter, stretch=1)
        self.plotter.clear()
        add_revolutions(self.plotter, process.planned_path(run, cal))
        self.plotter.reset_camera()
        self.plotter.show()


class ProcessThread(QThread):
    done = Signal(object)  # run folder, or an exception

    def __init__(self, run_folder):
        super().__init__()
        self.run_folder = run_folder

    def run(self):
        try:
            process.process_run(self.run_folder)
            self.done.emit(self.run_folder)
        except Exception as error:  # noqa: BLE001 (thread boundary: shown in the GUI)
            self.done.emit(error)


class MirrorThread(QThread):
    """Copies the spooled runs to the shared folder in the background, and
    keeps the heartbeats, so the GUI never waits for the network."""

    def __init__(self, share, spool):
        super().__init__()
        self.share, self.spool = share, spool
        # The GUI appends, this thread removes: list operations are atomic.
        self.mirrors = []
        self._stop = threading.Event()
        self.processing_alive = False
        self.runs = []  # the run list, newest first (stations.run_states)
        self.heartbeat = stations.Heartbeat(share, stations.CAPTURE_HEARTBEAT)
        self.watch = stations.Watch(share, stations.PROCESSING_HEARTBEAT)

    def run(self):
        last_beat = 0.0
        while not self._stop.is_set():
            self.processing_alive = self.watch.alive()
            try:
                self.runs = stations.run_states(self.share)
                stations.clean_spool(self.spool, self.share)
            except OSError:
                pass  # share unreachable: keep the last run list
            if time.monotonic() - last_beat >= stations.HEARTBEAT_S:
                try:
                    if self.heartbeat.path.parent.is_dir():
                        self.heartbeat.beat()
                        last_beat = time.monotonic()
                except OSError:
                    pass  # share unreachable
            for mirror in list(self.mirrors):
                try:
                    if mirror.sync():
                        self.mirrors.remove(mirror)
                except OSError:
                    pass  # share unreachable: the files stay spooled, retry

            self._stop.wait(MIRROR_INTERVAL_S)

    def stop(self):
        self._stop.set()
        self.wait(10_000)


def default_spool():
    return Path.home() / "digital_thread" / "spool"


class Job(QThread):
    """A session function in the background: `work(job)`, which may report
    `job.progress(done, total, text)` and read `job.cancelled`; its result or
    its error is emitted."""

    progressed = Signal(int, int, str)
    succeeded = Signal(object)
    failed = Signal(object)

    def __init__(self, work):
        super().__init__()
        self.work = work
        self.cancelled = False

    def run(self):
        try:
            result = self.work(self)
        except Exception as error:  # noqa: BLE001 (thread boundary: shown on the page)
            self.failed.emit(error)
        else:
            self.succeeded.emit(result)

    def progress(self, done, total, text):
        self.progressed.emit(done, total, text)


def mark(widget, error=None):
    """Outline a field in red with the error as its tooltip; None clears it."""
    widget.setStyleSheet(ERROR_STYLE if error else "")
    widget.setToolTip(str(error) if error else "")


def mark_cells(table, cells, error=None):
    """Colour table cells (row, column) with the error as their tooltip."""
    table.blockSignals(True)  # a colour is no edit
    for row, column in cells:
        item = table.item(row, column)
        if item is not None:
            item.setBackground(QColor(ERROR_COLOUR) if error else QBrush())
            item.setToolTip(str(error) if error else "")
    table.blockSignals(False)


def all_cells(table):
    return [(r, c) for r in range(table.rowCount()) for c in range(table.columnCount())]


def cell_text(table, row, column):
    item = table.item(row, column)
    return item.text() if item is not None else ""


def table_buttons(*buttons):
    row = QHBoxLayout()
    for text, slot in buttons:
        button = QPushButton(text)
        button.clicked.connect(slot)
        row.addWidget(button)
    return row


class SessionPage(QWidget):
    """A thin step page on the window's PlanSession: `load` fills the fields from
    the session, `apply` sets the session from the fields (InputError with the
    key or row named); `fields` maps input keys to their widgets."""

    def __init__(self, window):
        super().__init__()
        self.window = window
        self.fields = {}
        self.job = None
        self._loading = False
        self.inputs = QWidget()  # disabled while a job runs
        self.status = QLabel()
        self.status.setWordWrap(True)

    @property
    def session(self):
        return self.window.session

    def busy(self):
        return self.job is not None

    def changed(self, *_):
        """A field was edited: apply the fields; an input error is shown at its
        field."""
        if self.session is None or self._loading:
            return
        self.clear_errors()
        try:
            self.apply()
        except ValueError as error:  # InputError, or a planner check
            self.window.show_input_error(error)
            return
        self.window.update_steps()

    def clear_errors(self):
        for widgets in self.fields.values():
            for widget in widgets if isinstance(widgets, list) else [widgets]:
                mark(widget)
        self.status.setText("")

    def mark_error(self, error):
        """Mark the field of the error's key; False if it is not on this page."""
        widgets = self.fields.get(getattr(error, "key", None))
        if widgets is None:
            return False
        for widget in widgets if isinstance(widgets, list) else [widgets]:
            mark(widget, error)
        self.status.setText(f"Error: {error}")
        return True

    def start_job(self, work, done, text):
        self.job = Job(work)
        self.job.succeeded.connect(lambda result: self._ended(done, result))
        self.job.failed.connect(lambda error: self._ended(self.job_failed, error))
        self.status.setText(text)
        self.window.update_steps()
        self.job.start()
        return self.job

    def _ended(self, handler, value):
        self.job.wait()
        self.job = None
        handler(value)
        self.window.update_steps()

    def job_failed(self, error):
        if not self.window.show_input_error(error):
            self.status.setText(f"Error: {error}")


class ImportPage(SessionPage):
    """Import: the mandrel, the material and the machine; Build surface."""

    def __init__(self, window):
        super().__init__(window)
        file_row, self.mandrel_file = path_field(
            "Mandrel file", False, "Mandrel (*.step *.stp *.stl)"
        )
        self.axis_point = QLineEdit()
        self.axis_dir = QLineEdit()
        self.r_nonwind = QLineEdit()
        self.nonwind_range = QLineEdit()
        self.mesh_size = spin(5.0, 0.1, 100.0, 2, " mm")
        self.y_distance = spin(0.0, -10000.0, 10000.0, 1, " mm")
        self.y_distance.setToolTip(
            "Cell frame: the axis point's distance from BASE 1's origin along Y"
        )
        self.tow_width = spin(6.35, 0.01, 100.0, 2, " mm")
        self.tow_thickness = spin(0.25, 0.001, 10.0, 3, " mm")
        self.mu_mandrel = spin(0.2, 0.0, 5.0, 3)
        self.mu_tow = spin(0.15, 0.0, 5.0, 3)
        self.axis_point.setPlaceholderText("x, y, z (mm, STEP frame)")
        self.axis_dir.setPlaceholderText("x, y, z")
        self.r_nonwind.setPlaceholderText("empty: none")
        self.nonwind_range.setPlaceholderText("from, to (mm along the axis)")
        mandrel = QFormLayout()
        for label, widget in (
            ("Mandrel file (STEP, STL)", file_row),
            ("Axis point", self.axis_point),
            ("Axis direction", self.axis_dir),
            ("Non-wind radius (mm)", self.r_nonwind),
            ("Non-wind axial range", self.nonwind_range),
            ("Mesh size", self.mesh_size),
            ("Y distance", self.y_distance),
            ("Tow width", self.tow_width),
            ("Tow thickness", self.tow_thickness),
            ("μ mandrel-tow", self.mu_mandrel),
            ("μ tow-tow", self.mu_tow),
        ):
            mandrel.addRow(label, widget)
        self.machine_form = QFormLayout()  # filled on the first project
        self.machine_fields = {}
        columns = QHBoxLayout(self.inputs)
        columns.addLayout(mandrel, stretch=1)
        columns.addLayout(self.machine_form, stretch=1)
        self.fields = {
            "mandrel": self.mandrel_file,
            "mandrel.file": self.mandrel_file,
            "mandrel.axis_point": self.axis_point,
            "mandrel.axis_dir": self.axis_dir,
            "mandrel.r_nonwind": self.r_nonwind,
            "mandrel.nonwind_range": self.nonwind_range,
            "mandrel.y_distance": self.y_distance,
            "tow_width": self.tow_width,
            "tow_thickness": self.tow_thickness,
            "mu": [self.mu_mandrel, self.mu_tow],
        }
        self.mandrel_file.textChanged.connect(self.changed)
        for edit in (self.axis_point, self.axis_dir, self.r_nonwind):
            edit.editingFinished.connect(self.changed)
        self.nonwind_range.editingFinished.connect(self.changed)
        for box in (
            self.mesh_size,
            self.y_distance,
            self.tow_width,
            self.tow_thickness,
            self.mu_mandrel,
            self.mu_tow,
        ):
            box.valueChanged.connect(self.changed)
        window.surface_button.clicked.connect(self.build)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.addWidget(self.inputs)
        layout.addWidget(window.surface_button)
        layout.addWidget(self.status)
        layout.addWidget(self.summary)
        layout.addStretch()

    def load(self, session):
        from digital_thread.planning.session import text_of

        self._loading = True
        if not self.machine_fields:
            self.machine_form.addRow(QLabel("Machine (machine.json)"))
            for name in session.machine_texts():
                edit = QLineEdit()
                edit.editingFinished.connect(self.changed)
                self.machine_form.addRow(name, edit)
                self.machine_fields[name] = edit
                self.fields[f"machine.{name}"] = edit
        m = session.mandrel
        self.mandrel_file.setText("" if m.file is None else str(m.file))
        self.axis_point.setText(text_of(m.axis_point))
        self.axis_dir.setText(text_of(m.axis_dir))
        self.r_nonwind.setText(text_of(m.r_nonwind))
        self.nonwind_range.setText(text_of(m.nonwind_range))
        self.mesh_size.setValue(m.mesh_size)
        self.y_distance.setValue(m.y_distance)
        self.tow_width.setValue(session.material.tow_width)
        self.tow_thickness.setValue(session.material.tow_thickness)
        self.mu_mandrel.setValue(session.material.mu[0])
        self.mu_tow.setValue(session.material.mu[1])
        for name, text in session.machine_texts().items():
            self.machine_fields[name].setText(text)
        self.summary.setText("")
        self._loading = False
        self.clear_errors()

    def apply(self):
        from digital_thread.planning.session import Mandrel, Material, numbers

        session, file = self.session, self.mandrel_file.text().strip()
        r_nonwind = numbers(self.r_nonwind.text(), "mandrel.r_nonwind", 1)
        session.mandrel = Mandrel(
            Path(file) if file else None,
            numbers(self.axis_point.text(), "mandrel.axis_point", 3),
            numbers(self.axis_dir.text(), "mandrel.axis_dir", 3),
            r_nonwind and r_nonwind[0],
            numbers(self.nonwind_range.text(), "mandrel.nonwind_range", 2),
            self.mesh_size.value(),
            self.y_distance.value(),
        )
        session.material = Material(
            self.tow_width.value(),
            self.tow_thickness.value(),
            (self.mu_mandrel.value(), self.mu_tow.value()),
        )
        if self.machine_fields:
            session.set_machine_texts(
                {k: e.text() for k, e in self.machine_fields.items()}
            )

    def build(self):
        """Build the surface (or load it from the cache) in the background."""
        if not self.window.apply_pages():
            return
        session = self.session
        self.start_job(lambda job: session.surface(), self.built, "Building ...")

    def built(self, surface):
        self.status.setText("Surface ready (cached in the plan folder).")
        self.summary.setText(surface.summary())


class PlanPage(SessionPage):
    """Plan: plies or waypoints, a mesh for picking, Plan with progress and
    Cancel, the summary."""

    def __init__(self, window):
        super().__init__(window)
        self.mode = QComboBox()
        self.mode.addItem("Plies", "plies")
        self.mode.addItem("Waypoints", "waypoints")
        self.mode.currentIndexChanged.connect(self.mode_changed)
        # Plies: the start point and the ply table.
        self.start = QLineEdit()
        self.start.setPlaceholderText("x, y, z (mm), or picked on the mesh")
        self.start.editingFinished.connect(self.changed)
        self.plies = QTableWidget(0, len(PLY_HEADERS))
        self.plies.setHorizontalHeaderLabels(PLY_HEADERS)
        self.plies.itemChanged.connect(self.changed)
        plies = QWidget()
        column = QVBoxLayout(plies)
        start = QFormLayout()
        start.addRow("Start point", self.start)
        column.addLayout(start)
        column.addWidget(self.plies)
        column.addLayout(
            table_buttons(("Add ply", self.add_ply), ("Delete ply", self.delete_ply))
        )
        # Waypoints: the table.
        self.waypoints = QTableWidget(0, len(WAYPOINT_HEADERS))
        self.waypoints.setHorizontalHeaderLabels(WAYPOINT_HEADERS)
        self.waypoints.itemChanged.connect(self.changed)
        waypoints = QWidget()
        column = QVBoxLayout(waypoints)
        column.addWidget(self.waypoints)
        column.addLayout(
            table_buttons(
                ("Add", self.add_waypoint),
                ("Delete", self.delete_waypoint),
                ("Up", lambda: self.move_waypoint(-1)),
                ("Down", lambda: self.move_waypoint(1)),
                ("Load CSV ...", self.load_csv),
                ("Save CSV ...", self.save_csv),
            )
        )
        self.tables = QStackedWidget()
        self.tables.addWidget(plies)
        self.tables.addWidget(waypoints)
        mode = QFormLayout()
        mode.addRow("Mode", self.mode)
        inputs = QVBoxLayout(self.inputs)
        inputs.setContentsMargins(0, 0, 0, 0)
        inputs.addLayout(mode)
        inputs.addWidget(self.tables)
        self.fields = {
            "mode": self.mode,
            "start": self.start,
            "plies": self.plies,
            "waypoints": self.waypoints,
            **dict.fromkeys(("X", "Y", "Z", "turnaround"), self.waypoints),
        }
        # Plan, progress and Cancel, the summary.
        window.plan_button.clicked.connect(self.plan)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setMinimumHeight(64)
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel)
        self.progress = QProgressBar()
        self.progress_text = QLabel()
        self.summary = QPlainTextEdit()
        self.summary.setReadOnly(True)
        buttons = QHBoxLayout()
        buttons.addWidget(window.plan_button, stretch=1)
        buttons.addWidget(self.cancel_button)
        left = QVBoxLayout()
        left.addWidget(self.inputs, stretch=2)
        left.addLayout(buttons)
        left.addWidget(self.progress)
        left.addWidget(self.progress_text)
        left.addWidget(self.status)
        left.addWidget(self.summary, stretch=1)
        # The mesh for picking, created on demand.
        self.plotter = None
        self.mesh_button = QPushButton("Show mesh for picking")
        self.mesh_button.clicked.connect(self.show_mesh)
        self.viewer = QVBoxLayout()
        self.viewer.addWidget(self.mesh_button)
        self.viewer.addWidget(
            QLabel(
                "Right-click the mesh: fills the start point (plies) or the "
                "selected waypoint row, snapped to the surface."
            )
        )
        layout = QHBoxLayout(self)
        layout.addLayout(left, stretch=1)
        layout.addLayout(self.viewer, stretch=1)

    # Fields -------------------------------------------------------------------

    def load(self, session):
        from digital_thread.planning.session import PLY_COLUMNS, ply_texts, text_of

        self._loading = True
        self.mode.setCurrentIndex(self.mode.findData(session.mode))
        self.tables.setCurrentIndex(self.mode.currentIndex())
        self.start.setText(text_of(session.start))
        self.plies.blockSignals(True)
        self.plies.setRowCount(0)
        for ply in session.plies:
            texts = ply_texts(ply)
            self._set_row(self.plies, None, [texts[c] for c in PLY_COLUMNS])
        self.plies.blockSignals(False)
        self._load_waypoints(session.waypoints)
        plan = session.load_plan()
        self.summary.setPlainText("" if plan is None else plan.summary())
        self._loading = False
        self.clear_errors()

    def _load_waypoints(self, rows):
        from digital_thread.planning.session import text_of

        self.waypoints.blockSignals(True)
        self.waypoints.setRowCount(0)
        for r in rows:
            texts = [text_of(float(v)) for v in (r.x, r.y, r.z)]
            self._set_row(self.waypoints, None, [*texts, r.turnaround, str(r.wraps)])
        self.waypoints.blockSignals(False)

    @staticmethod
    def _set_row(table, row, values):
        """Fill a table row (None: a new last row); a bool is a checkbox."""
        if row is None:
            row = table.rowCount()
            table.insertRow(row)
        for column, value in enumerate(values):
            if isinstance(value, bool):
                item = QTableWidgetItem()
                item.setFlags(
                    Qt.ItemFlag.ItemIsUserCheckable
                    | Qt.ItemFlag.ItemIsEnabled
                    | Qt.ItemFlag.ItemIsSelectable
                )
                item.setCheckState(
                    Qt.CheckState.Checked if value else Qt.CheckState.Unchecked
                )
            else:
                item = QTableWidgetItem(value)
            table.setItem(row, column, item)
        return row

    def apply(self):
        from digital_thread.planning.session import (
            PLY_COLUMNS,
            numbers,
            ply_from_texts,
            waypoint_from_texts,
        )

        session = self.session
        session.mode = self.mode.currentData()
        start = numbers(self.start.text(), "start", 3)
        session.start = list(start) if start else None
        session.plies = [
            ply_from_texts(
                {c: cell_text(self.plies, i, j) for j, c in enumerate(PLY_COLUMNS)}, i
            )
            for i in range(self.plies.rowCount())
        ]
        table = self.waypoints

        def texts(i):
            checked = table.item(i, 3).checkState() == Qt.CheckState.Checked
            return {
                "X": cell_text(table, i, 0),
                "Y": cell_text(table, i, 1),
                "Z": cell_text(table, i, 2),
                "turnaround": "true" if checked else "false",
                "wraps": cell_text(table, i, 4),
            }

        session.waypoints = [
            waypoint_from_texts(texts(i), i) for i in range(table.rowCount())
        ]

    def clear_errors(self):
        super().clear_errors()
        for table in (self.plies, self.waypoints):
            mark_cells(table, all_cells(table))

    def mark_error(self, error):
        from digital_thread.planning.session import PLY_COLUMNS

        key, row = getattr(error, "key", None), getattr(error, "row", None)
        if row is not None:
            cells = [(row, c) for c in range(self.waypoints.columnCount())]
            mark_cells(self.waypoints, cells, error)
        elif key and (found := re.match(r"plies\[(\d+)\](?:\.(\w+))?", key)):
            ply, name = int(found[1]), found[2]
            columns = [PLY_COLUMNS.index(name)] if name in PLY_COLUMNS else range(6)
            mark_cells(self.plies, [(ply, c) for c in columns], error)
        else:
            return super().mark_error(error)
        self.status.setText(f"Error: {error}")
        return True

    def mode_changed(self, index):
        self.tables.setCurrentIndex(index)
        self.changed()

    # Tables -------------------------------------------------------------------

    def add_ply(self):
        self._set_row(self.plies, None, ["helical", "45", "", "", "", ""])
        self.changed()

    def delete_ply(self):
        if self.plies.currentRow() >= 0:
            self.plies.removeRow(self.plies.currentRow())
            self.changed()

    def add_waypoint(self):
        """A new row after the selected one (0, 0, 0 until typed or picked)."""
        row = self.waypoints.currentRow() + 1 or self.waypoints.rowCount()
        self.waypoints.blockSignals(True)
        self.waypoints.insertRow(row)
        self._set_row(self.waypoints, row, ["0", "0", "0", False, "0"])
        self.waypoints.blockSignals(False)
        self.waypoints.setCurrentCell(row, 0)
        self.changed()
        return row

    def delete_waypoint(self):
        if self.waypoints.currentRow() >= 0:
            self.waypoints.removeRow(self.waypoints.currentRow())
            self.changed()

    def move_waypoint(self, step):
        """Move the selected row up (-1) or down (+1)."""
        i = self.waypoints.currentRow()
        if not self.session.move_waypoint(i, step):
            return
        self._load_waypoints(self.session.waypoints)
        self.waypoints.setCurrentCell(i + step, 0)
        self.changed()

    @reported
    def load_csv(self, file=None):
        if file is None:
            file, _ = QFileDialog.getOpenFileName(
                self, "Load waypoints", "", "CSV (*.csv)"
            )
        if file:
            self.session.load_waypoints(file)
            self._load_waypoints(self.session.waypoints)
            self.changed()

    @reported
    def save_csv(self, file=None):
        if file is None:
            file, _ = QFileDialog.getSaveFileName(
                self, "Save waypoints", "", "CSV (*.csv)"
            )
        if file and self.window.apply_pages():
            self.session.save_waypoints(file)
            self.status.setText(f"Saved {Path(file).name}")

    # Mesh picking ---------------------------------------------------------------

    @reported
    def show_mesh(self):
        """The winding surface in a small viewer; right-click picks a point."""
        from pyvistaqt import QtInteractor

        from digital_thread.planning.viewer import _surface_mesh

        if self.session is None:
            raise ValueError("open a plan folder first")
        surface = self.session.surface()
        if self.plotter is None:
            self.plotter = QtInteractor(self)
            self.viewer.insertWidget(1, self.plotter, stretch=1)
            self.plotter.enable_surface_point_picking(
                self.picked, show_message=False, show_point=False
            )
        self.plotter.add_mesh(
            _surface_mesh(surface), color="lightgrey", show_edges=True, name="mesh"
        )
        self.plotter.reset_camera()

    @reported
    def picked(self, point):
        """Fill the start point (plies) or the selected waypoint row (a new one
        without a selection) with the surface point nearest to `point`."""
        from digital_thread.planning.session import text_of

        snapped = self.session.snap(point)
        if self.mode.currentData() == "plies":
            self.start.setText(text_of(snapped))
        else:
            row = self.waypoints.currentRow()
            if row < 0:
                row = self.add_waypoint()
            self.waypoints.blockSignals(True)
            for column, value in enumerate(snapped):
                self.waypoints.setItem(row, column, QTableWidgetItem(text_of(value)))
            self.waypoints.blockSignals(False)
        self.changed()

    # Plan ---------------------------------------------------------------------

    def plan(self):
        """Plan in the background with progress and Cancel."""
        if not self.window.apply_pages():
            return
        session = self.session
        job = self.start_job(
            lambda job: session.plan(job.progress, lambda: job.cancelled),
            self.planned,
            "Planning ...",
        )
        job.progressed.connect(self.progressed)
        self.progress.setValue(0)
        self.progress_text.setText("")
        self.cancel_button.setEnabled(True)

    def cancel(self):
        if self.job is not None:
            self.job.cancelled = True
            self.status.setText("Cancelling ...")

    def progressed(self, done, total, text):
        self.progress.setMaximum(total)
        self.progress.setValue(done)
        self.progress_text.setText(f"{done} of {total} parts laid ({text})")

    def planned(self, plan):
        self.cancel_button.setEnabled(False)
        self.status.setText("Planned: plan.npz written.")
        self.summary.setPlainText(plan.summary())

    def job_failed(self, error):
        from digital_thread.planning.session import Cancelled

        self.cancel_button.setEnabled(False)
        if isinstance(error, Cancelled):
            self.status.setText("Cancelled: nothing written.")
            return
        super().job_failed(error)
        self.status.setText(f"Error: {error}")


class SimulatePage(SessionPage):
    """Simulate: the plan and its machine path in one embedded viewer, the slider
    stepping through circuits or program moves; the summary with the P7 flags;
    Write program. The machine path is computed in the background."""

    MOVES = "moves"

    def __init__(self, window):
        super().__init__(window)
        self.viewer = None  # the P8a Viewer on a QtInteractor, after Simulate
        self.plotter = None
        self.steps = {}  # "circuits" / MOVES -> the viewer's steps
        window.simulate_button.clicked.connect(self.simulate)
        window.program_button.clicked.connect(self.write_program)
        self.stepping = QComboBox()
        self.stepping.addItem("Circuits", "circuits")
        self.stepping.addItem("Program moves", self.MOVES)
        self.stepping.setCurrentIndex(1)
        self.stepping.currentIndexChanged.connect(self.stepping_changed)
        self.summary = QPlainTextEdit()
        self.summary.setReadOnly(True)
        form = QFormLayout()
        form.addRow("Slider steps", self.stepping)
        left = QVBoxLayout()
        left.addWidget(window.simulate_button)
        left.addLayout(form)
        left.addWidget(self.status)
        left.addWidget(self.summary, stretch=1)
        left.addWidget(window.program_button)
        self.view = QVBoxLayout()
        self.view.addWidget(QLabel("Simulate shows the plan and the machine path."))
        layout = QHBoxLayout(self)
        layout.addLayout(left, stretch=1)
        layout.addLayout(self.view, stretch=2)

    def load(self, session):
        """A new project: the old scene is dropped."""
        self.drop_viewer()
        self.summary.setPlainText("")
        self.status.setText("")

    def apply(self):
        pass  # no inputs

    def drop_viewer(self):
        if self.plotter is not None:
            self.view.removeWidget(self.plotter)
            self.plotter.close()
            self.plotter.deleteLater()
        self.viewer = self.plotter = None
        self.steps = {}

    def simulate(self):
        """Compute the machine path in the background, then show the scene."""
        if not self.window.apply_pages():
            return
        session = self.session
        self.start_job(
            lambda job: session.machine_path(),
            self.show_scene,
            "Computing the machine path ...",
        )

    def show_scene(self, machine_path):
        """The plan (circuits) and the machine path (moves) in one viewer."""
        from pyvistaqt import QtInteractor

        from digital_thread.planning.plies import Plan
        from digital_thread.planning.viewer import Viewer
        from digital_thread.planning.viewer_layers import (
            add_machine_path,
            add_plan,
            add_waypoints,
        )

        self.drop_viewer()
        session = self.session
        plan = session.load_plan()
        self.plotter = QtInteractor(self)
        self.view.addWidget(self.plotter, stretch=1)
        viewer = Viewer(
            session.surface(), machine=session.machine, plotter=self.plotter
        )
        if isinstance(plan, Plan):
            add_plan(viewer, plan)
        else:  # a waypoint path: the slider steps along its points
            add_waypoints(viewer, plan, "plan")
        self.steps["circuits"] = viewer.take_steps()
        add_machine_path(viewer, machine_path)
        self.steps[self.MOVES] = viewer.take_steps()
        self.viewer = viewer
        self.stepping_changed()
        viewer.plotter.camera_position = "iso"
        self.summary.setPlainText(f"{plan.summary()}\n\n{machine_path.summary()}")
        self.status.setText("Simulated: step with the slider or the Left/Right keys.")

    def stepping_changed(self, *_):
        """The slider steps through circuits or program moves."""
        if self.viewer is not None:
            self.viewer.use_steps(self.steps[self.stepping.currentData()])

    def write_program(self):
        """Write winding.src in the background (with the machine path)."""
        if not self.window.apply_pages():
            return
        session = self.session
        self.start_job(
            lambda job: session.write_program(), self.written, "Writing the program ..."
        )

    def written(self, file):
        self.status.setText(f"Program written: {file}")


class MainWindow(QMainWindow):
    """The guided window: a step bar above a page per step (notebook 02, P8b)."""

    def __init__(self, camera, store=None, share=None, spool=None):
        """`share` selects the capture role (section 8): runs are recorded into
        `spool` and handed over to the processing station through `share`."""
        super().__init__()
        self.setWindowTitle("Digital thread")
        self.session = None  # the open project (PlanSession), None before
        self.camera = camera
        self.store = store or QSettings("UniSQ", "DigitalThread")
        self.share = Path(share) if share is not None else None
        self.spool = Path(spool) if spool is not None else default_spool()
        self.recorded_here = set()  # run IDs recorded in this session
        self._mirrors = {}
        self.mirror_thread = None
        if self.share is not None:
            self.mirror_thread = MirrorThread(self.share, self.spool)
        self.offline_banner = QLabel(
            "Processing station offline: capture works, jobs wait until it is started."
        )
        self.offline_banner.setStyleSheet("background: #c62828; color: white;")
        self.offline_banner.setMinimumHeight(40)
        self.offline_banner.hide()
        if self.share is not None:
            self.mirror_thread.start()
            self.banner_timer = QTimer(self)
            self.banner_timer.timeout.connect(self.show_liveness)
            self.banner_timer.start(BANNER_REFRESH_MS)
            self.resume_spooled_runs()
        self.monitor = QTabWidget()  # the Monitor step
        self.preview = PreviewTab(self)
        self.calibration = CalibrationTab(self)
        self.record = RecordTab(self)
        self.results = ResultsTab(self)
        for widget, name in (
            (self.preview, "Preview"),
            (self.calibration, "Calibration"),
            (self.record, "Record"),
        ):
            self.monitor.addTab(widget, name)
        # The step functions, enabled from available().
        self.surface_button = touch_button("Build surface")
        self.plan_button = touch_button("Plan")
        self.simulate_button = touch_button("Simulate")
        self.program_button = touch_button("Write program")
        self.import_page = ImportPage(self)
        self.plan_page = PlanPage(self)
        self.simulate_page = SimulatePage(self)
        self.pages = QStackedWidget()
        for page in (
            self.import_page,
            self.plan_page,
            self.simulate_page,
            self.monitor,
            self.results,
        ):
            self.pages.addWidget(page)
        self._build_step_bar()
        self._build_menu()
        self.camera_banner = QLabel()
        self.camera_banner.setStyleSheet("background: #c62828; color: white;")
        self.camera_banner.setMinimumHeight(40)
        self.camera_banner.setWordWrap(True)
        self.camera_banner.hide()
        central = QWidget()
        column = QVBoxLayout(central)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.camera_banner)
        column.addWidget(self.offline_banner)
        column.addLayout(self.step_bar)
        column.addWidget(self.pages, stretch=1)
        self.setCentralWidget(central)
        self.grabber = Grabber(camera, self.preview.pin_input.currentData())
        self.grabber.frame.connect(self.on_frame)
        self.grabber.lost.connect(self.camera_lost)
        self.grabber.start()
        self._processing = None
        self.go_to(0)

    # Step bar and pages ---------------------------------------------------------

    def _build_step_bar(self):
        self.step_buttons = QButtonGroup(self)
        self.step_bar = QHBoxLayout()
        self.back_button = QPushButton("< Back")
        self.next_button = QPushButton("Next >")
        self.back_button.clicked.connect(lambda: self.go_to(self.step_index() - 1))
        self.next_button.clicked.connect(lambda: self.go_to(self.step_index() + 1))
        self.step_bar.addWidget(self.back_button)
        for i, name in enumerate(STEPS):
            button = QPushButton(name)
            button.setCheckable(True)
            button.setMinimumHeight(48)
            self.step_buttons.addButton(button, i)
            self.step_bar.addWidget(button, stretch=1)
        self.step_buttons.idClicked.connect(self.go_to)
        self.step_bar.addWidget(self.next_button)
        self.close_button = QPushButton("Close")  # the touchscreen has no title bar
        self.close_button.clicked.connect(self.close)
        self.step_bar.addWidget(self.close_button)

    def _build_menu(self):
        menu = self.menuBar().addMenu("&File")
        for text, slot in (
            ("&Open plan folder ...", self.choose_project),
            ("&Save", self.save_project),
            ("Save &as ...", self.choose_save_as),
        ):
            menu.addAction(text).triggered.connect(slot)

    def step_names(self):
        return list(STEPS)

    def tab_names(self):
        """The sub-tabs of the Monitor step."""
        return [self.monitor.tabText(i) for i in range(self.monitor.count())]

    def step_index(self):
        return self.pages.currentIndex()

    def current_step(self):
        return STEPS[self.step_index()]

    def go_to(self, index):
        """Show step `index` (clamped); every step is always reachable."""
        index = max(0, min(index, len(STEPS) - 1))
        self.pages.setCurrentIndex(index)
        self.step_buttons.button(index).setChecked(True)
        self.back_button.setEnabled(index > 0)
        self.next_button.setEnabled(index < len(STEPS) - 1)
        self.update_steps()

    def current_page(self):
        """The visible page; within Monitor its sub-tab."""
        page = self.pages.currentWidget()
        return self.monitor.currentWidget() if page is self.monitor else page

    def show_page(self, widget):
        """Show a page, also a Monitor sub-tab."""
        if self.monitor.indexOf(widget) >= 0:
            self.monitor.setCurrentWidget(widget)
            widget = self.monitor
        self.go_to(self.pages.indexOf(widget))

    def ticked(self):
        """The steps whose outputs exist."""
        return [
            name
            for i, name in enumerate(STEPS)
            if self.step_buttons.button(i).text().startswith(TICK)
        ]

    def update_steps(self):
        """Ticks from the project's outputs; functions enabled or disabled with a
        tooltip naming the missing data."""
        session = self.session
        if session is None:
            missing = dict.fromkeys(
                (
                    "surface",
                    "plan",
                    "machine_path",
                    "write_program",
                    "record",
                    "results",
                ),
                NO_PROJECT,
            )
            done = [False] * len(STEPS)
        else:
            missing = session.available()
            done = list(session.done().values())  # in the order of STEPS
        for i, name in enumerate(STEPS):
            self.step_buttons.button(i).setText(TICK * done[i] + name)
        busy = any(page.busy() for page in self.session_pages())  # a job runs
        for button, key in (
            (self.surface_button, "surface"),
            (self.plan_button, "plan"),
            (self.simulate_button, "machine_path"),
            (self.program_button, "write_program"),
        ):
            button.setEnabled(not missing[key] and not busy)
            button.setToolTip(
                "Needs: " + ", ".join(missing[key]) if missing[key] else ""
            )
        # Recording into the project needs the E1 at touch-down of its plan; the
        # capture role and recording without a project need nothing of a plan.
        record = missing["record"] if self.record.project_runs() else []
        self.record.reference_button.setEnabled(not record)
        self.record.reference_button.setToolTip(
            "Needs: " + ", ".join(record) if record else ""
        )
        self.import_page.inputs.setEnabled(not busy)
        self.plan_page.inputs.setEnabled(not busy)
        if self.share is None:
            self.results.list_project_runs(session)

    # Project ----------------------------------------------------------------------

    def open_project(self, folder):
        """Open a plan folder as the project."""
        from digital_thread.planning.session import PlanSession

        self.session = PlanSession(Path(folder))
        self._project_changed()

    def save_project(self):
        if self.session is None:
            self.choose_save_as()
            return
        if self.apply_pages():
            self.session.save()
        self.update_steps()

    def save_project_as(self, folder):
        """Save the project into another plan folder, which becomes the project."""
        if self.session is None:
            from digital_thread.planning.session import PlanSession

            self.session = PlanSession(Path(folder))
            if self.apply_pages():  # what was typed before the project
                self.session.save()
        elif self.apply_pages():
            self.session.save_as(Path(folder))
        self._project_changed()

    def session_pages(self):
        return self.import_page, self.plan_page, self.simulate_page

    def apply_pages(self):
        """Set the project from the Import and Plan fields; False, with the error
        shown at its field, when an input is wrong."""
        if self.session is None:
            return False
        for page in (self.import_page, self.plan_page):
            page.clear_errors()
        for page in (self.import_page, self.plan_page):
            try:
                page.apply()
            except ValueError as error:
                self.show_input_error(error)
                return False
        return True

    def show_input_error(self, error):
        """Show an input error at its field or row on its page; False if the
        error names no field."""
        return any(
            page.mark_error(error) for page in (self.import_page, self.plan_page)
        )

    def choose_project(self):
        folder = QFileDialog.getExistingDirectory(self, "Open plan folder")
        if folder:
            self._guarded(self.open_project, folder)

    def choose_save_as(self):
        folder = QFileDialog.getExistingDirectory(self, "Save plan folder as")
        if folder:
            self._guarded(self.save_project_as, folder)

    def _guarded(self, action, folder):
        try:
            action(folder)
        except (ValueError, OSError) as error:
            QMessageBox.critical(self, "Plan folder", str(error))

    def _project_changed(self):
        self.setWindowTitle(f"Digital thread - {self.session.folder.name}")
        self.import_page.load(self.session)
        self.plan_page.load(self.session)
        self.simulate_page.load(self.session)
        self.update_steps()

    # Camera -------------------------------------------------------------------------

    def on_frame(self, raw, timestamp_s, generation):
        try:
            if not self.grabber.current(generation):
                return  # grabbed before the last trigger switch
            if self.current_page() is self.preview:
                self.preview.show_frame(raw)
            self.record.on_frame(raw, timestamp_s)
            self.calibration.on_frame(raw, timestamp_s)
        finally:
            self.grabber.handled()

    def camera_lost(self, message):
        self.camera_banner.setText(
            "Camera lost: check the USB cable and the power supply, then restart "
            f"the app. ({message})"
        )
        self.camera_banner.show()
        if self.record.active():
            self.record.stop()
            self.record.status.setText(
                "Camera lost: the recording broke off.\n" + self.record.status.text()
            )

    def set_trigger(self, mode):
        self.grabber.set_trigger(mode)

    def release_trigger(self):
        """Back to free run, unless a recording or marker capture still needs the pin."""
        if not (self.record.active() or self.calibration.capturing()):
            self.grabber.set_trigger("free")

    def set_exposure(self, value):
        with self.grabber.lock:
            self.camera.set_exposure_us(value)

    def set_gain(self, value):
        with self.grabber.lock:
            self.camera.set_gain_db(value)

    def show_liveness(self):
        self.offline_banner.setVisible(not self.mirror_thread.processing_alive)

    def shared_run(self, run_id):
        """The run's folder in the shared folder (None without the capture role)."""
        return None if self.share is None else self.share / stations.RUNS / run_id

    def mirror(self, spool_folder, recorded_here=True):
        """Start copying a spooled run to the shared folder (once per run: a new
        reference in the same run keeps its mirror)."""
        if self.share is None or spool_folder.name in self._mirrors:
            return
        mirror = stations.Mirror(spool_folder, self.shared_run(spool_folder.name))
        self._mirrors[spool_folder.name] = mirror
        self.mirror_thread.mirrors.append(mirror)
        if recorded_here:
            self.recorded_here.add(spool_folder.name)

    def resume_spooled_runs(self):
        """Runs left in the spool by an earlier session (closed during an
        outage, or before the copy was complete) are finished and handed over."""
        if not self.spool.is_dir():
            return
        for folder in sorted(self.spool.iterdir()):
            if (folder / "run.json").exists():
                self.mirror(folder, recorded_here=False)
                self.hand_over(folder)

    def hand_over(self, spool_folder):
        """After Stop: the run becomes a job once every file is copied."""
        self._mirrors[spool_folder.name].finish()

    def process(self, run_folder):
        self.record.status.setText(self.record.status.text() + "\nProcessing ...")
        self._processing = ProcessThread(run_folder)
        self._processing.done.connect(self.processed)
        self._processing.start()

    def processed(self, result):
        if isinstance(result, Exception):
            QMessageBox.critical(self, "Processing failed", str(result))
            return
        self.record.status.setText(self.record.status.text() + " done.")
        self.results.open(result)
        self.show_page(self.results)

    def closeEvent(self, event):
        if self.record.active():
            QMessageBox.warning(self, "Close", "Stop the recording first.")
            event.ignore()
            return
        for page in self.session_pages():
            if page.job is not None:
                page.job.cancelled = True
                page.job.wait()
        self.simulate_page.drop_viewer()
        if self.results.plotter is not None:
            self.results.plotter.close()
        if self.mirror_thread is not None:
            self.mirror_thread.stop()
        self.grabber.stop()
        if self.grabber.lost_message is None:  # a lost camera cannot be closed
            self.camera.close()
        super().closeEvent(event)


def main(argv=None):
    """The guided app on the workstation; the capture role (section 8) stays
    reachable through hidden options for the Pi added later."""
    parser = argparse.ArgumentParser(description="Guided winding app.")
    parser.add_argument("--project", help="plan folder opened at the start")
    parser.add_argument("--replay", help="run folder served by a replay camera")
    parser.add_argument(
        "--speed", type=float, default=1.0, help="replay speed-up (1: nominal period)"
    )
    parser.add_argument("--role", choices=["capture"], help=argparse.SUPPRESS)
    parser.add_argument("--share", help=argparse.SUPPRESS)  # capture role
    parser.add_argument("--spool", help=argparse.SUPPRESS)  # capture role
    args = parser.parse_args(argv)
    if args.role == "capture" and not args.share:
        parser.error("--role capture needs --share")
    app = QApplication.instance() or QApplication(sys.argv)
    font = app.font()
    font.setPointSize(TOUCH_FONT)
    app.setFont(QFont(font))
    if args.replay:
        camera = ReplayCamera(args.replay, speed=args.speed, loop=True)
    else:
        camera = BaslerCamera()
    share = args.share if args.role == "capture" else None
    window = MainWindow(camera, share=share, spool=args.spool)
    if args.project:
        window.open_project(args.project)
    window.showMaximized()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
