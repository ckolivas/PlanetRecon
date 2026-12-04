"""Qt6 capture workflow with owned workers and full-resolution scientific saves."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import threading
import time

import numpy as np
from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QHBoxLayout,
    QLabel, QLineEdit, QMainWindow, QPlainTextEdit, QProgressBar,
    QPushButton, QScrollArea, QSplitter, QTabWidget, QVBoxLayout, QWidget,
)

from planetrecon.export import ExportCancelled, ExportConfig, check_destination, export_result
from planetrecon.ser_export import SERExportReport, export_filtered_ser, export_frame_mask
from planetrecon.gui.common import (
    PREPROCESSING_KEYS, compute_display_levels, confirm_save_path, dialog_directory,
    run_app, widget_change_signal,
)
from planetrecon.gui.controls import ConfigControls
from planetrecon.gui.preview import display_result_preview
from planetrecon.gui.help import CACHE_VALIDATION_HELP
from planetrecon.gui.quality import QualityPlot
from planetrecon.jobs import JobHandle, result_from_payload, start_stack_job
from planetrecon.pipeline.stack_quality import describe as describe_stack_quality
from planetrecon.reconstruction import ReconstructionConfig
from planetrecon.runtime import detected_thread_count


# Capture sets (*.planetrecon-set) list several captures of one target, stacked as one.
CAPTURE_FILTER = 'Captures (*.ser *.avi *.planetrecon-set)'


def _draw_arrow(painter, points, colour, head, label, label_at_head=False):
    """An outlined polyline arrow from ``points[0]`` to its head at ``points[-1]``, labelled at the tail
    (or just beyond the head)."""
    path = QPainterPath(points[0])
    for p in points[1:]:
        path.lineTo(p)
    tip, back = points[-1], points[max(0, len(points) - 4)]
    dx, dy = tip.x() - back.x(), tip.y() - back.y()
    length = max(float(np.hypot(dx, dy)), 1e-9)
    ux, uy = dx / length, dy / length
    base = QPointF(tip.x() - head * ux, tip.y() - head * uy)
    wing = QPointF(-uy * head * .5, ux * head * .5)
    triangle = QPolygonF([tip, base + wing, base - wing])
    for pen_colour, width in ((QColor(0, 0, 0, 200), 5.), (colour, 2.5)):
        painter.setPen(QPen(pen_colour, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)
        painter.setBrush(pen_colour)
        painter.drawPolygon(triangle)
    # Label beyond the tail, away from the head and the arc (or beyond the head).
    tail, after = ((points[-1], points[max(0, len(points) - 4)]) if label_at_head
                   else (points[0], points[min(3, len(points) - 1)]))
    tx, ty = tail.x() - after.x(), tail.y() - after.y()
    norm = max(float(np.hypot(tx, ty)), 1e-9)
    metrics = painter.fontMetrics()
    width, height = metrics.horizontalAdvance(label), metrics.ascent()
    anchor = QPointF(tail.x() + 8. * tx / norm, tail.y() + 8. * ty / norm + height / 2)
    if tx < 0:
        anchor.setX(anchor.x() - width)
    painter.setPen(colour)
    painter.drawText(anchor, label)


def _to_qimage(image, black=None, white=None, validity=None):
    raw = np.asarray(image)
    is_int = raw.dtype.kind in 'ui'
    arr = raw if is_int else np.asarray(raw, dtype=np.float64)
    if is_int and validity is None:
        valid = None
    else:
        valid = np.ones(arr.shape, dtype=bool) if is_int else np.isfinite(arr)
        if validity is not None:
            mask = np.asarray(validity, dtype=bool)
            if mask.ndim == 2 and arr.ndim == 3:
                mask = mask[..., None]
            valid &= mask
    if black is None or white is None:
        finite = arr if valid is None else arr[valid]
        if black is None:
            black = float(np.percentile(finite, 1)) if finite.size else 0.
        automatic_white = white is None
        if automatic_white:
            full_scale = float(np.iinfo(raw.dtype).max) if is_int else float('inf')
            white = min(1.43 * float(finite.max()), full_scale) if finite.size else 1.
    else:
        automatic_white = False
    if white <= black:
        if automatic_white:
            black = white - 1.
        else:
            white = black + 1.
    scale = 255.0 / (white - black)
    if valid is None:
        u8 = np.clip((arr - black) * scale, 0.0, 255.0).astype(np.uint8)
        rgb8 = np.repeat(u8[..., None], 3, axis=2) if u8.ndim == 2 else np.ascontiguousarray(u8)
    else:
        u8 = np.clip((np.where(valid, arr, black) - black) * scale, 0.0, 255.0).astype(np.uint8)
        rgb8 = np.repeat(u8[..., None], 3, axis=2) if u8.ndim == 2 else np.ascontiguousarray(u8)
        supported = valid if arr.ndim == 2 else valid.all(axis=2)
        # Magenta marks incomplete colour support; it never enters the science array.
        rgb8[~supported] = (180, 40, 160)
    h, w = rgb8.shape[:2]
    return QImage(rgb8.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


def create_app(argv=None):
    return QApplication.instance() or QApplication(sys.argv if argv is None else argv)


class ExportWorker(QThread):
    outcome = Signal(object, object)

    def __init__(self, result, path, config, overwrite, ims=None):
        super().__init__()
        self.result, self.path, self.config, self.overwrite = result, path, config, overwrite
        self.ims = ims  # (capture, site text) to save WinJUPOS measurements too.
        self.ims_status = self.ims_error = ''
        self.cancel_event = threading.Event()

    def run(self):
        try:
            report = export_result(self.result, self.path, self.config, overwrite=self.overwrite,
                                   should_cancel=self.cancel_event.is_set)
            if self.ims is not None:
                self._save_ims(report.path)
            self.outcome.emit(report, None)
        except Exception as exc:
            self.outcome.emit(None, exc)
        finally:
            self.result = None

    def _save_ims(self, image):
        from planetrecon.winjupos import save_stack_ims
        try:
            path, note = save_stack_ims(self.result, image, *self.ims)
            self.ims_status = f'WinJUPOS measurements: {path}' + (f' ({note})' if note else '')
        except Exception as exc:  # The image is already saved: report this separately.
            self.ims_status = self.ims_error = f'WinJUPOS measurements not saved: {exc}'


def stack_quality_text(result):
    """The result's stack quality line, or '' when it has none (e.g. intermediate snapshots)."""
    quality = result.provenance.get('stack_quality')
    if not quality:
        return ''
    return quality['unavailable'] if 'unavailable' in quality else describe_stack_quality(quality)


class SERExportWorker(QThread):
    outcome = Signal(object, object)
    progress = Signal(str, int, int)

    def __init__(self, source, path, config, cache_path, digest, validation, overwrite, minimum_quality=None,
                 verify_cache=True):
        super().__init__()
        self.verify_cache = verify_cache
        self.source, self.path, self.config = source, path, config
        self.cache_path, self.digest = cache_path, digest
        self.validation, self.overwrite = validation, overwrite
        self.minimum_quality = minimum_quality
        self.cancel_event = threading.Event()

    def run(self):
        from planetrecon.pipeline.preprocess_cache import CacheValidation
        try:
            validation = CacheValidation(**self.validation) if self.validation else None
            report = export_filtered_ser(self.source, self.path, self.config,
                cache_path=self.cache_path, expected_digest=self.digest, validation=validation,
                overwrite=self.overwrite, should_cancel=self.cancel_event.is_set,
                on_progress=self.progress.emit, minimum_quality=self.minimum_quality,
                verify_cache=self.verify_cache)
            self.outcome.emit(report, None)
        except Exception as exc:
            self.outcome.emit(None, exc)


def _snap_region(x0, y0, x1, y1, width, height):
    """A region (x, y, width, height) from a dragged box in detector pixels: even origin and size (the
    colour filter pattern is kept), within the frame, at least the minimum size; None when the frame is
    too small."""
    from planetrecon.io.region import MIN_SIZE
    width, height = int(width) // 2 * 2, int(height) // 2 * 2
    if width < MIN_SIZE or height < MIN_SIZE:
        return None
    x = int(np.floor(x0 / 2)) * 2
    y = int(np.floor(y0 / 2)) * 2
    w = max(MIN_SIZE, int(np.ceil((x1 - x) / 2)) * 2)
    h = max(MIN_SIZE, int(np.ceil((y1 - y) / 2)) * 2)
    w, h = min(w, width), min(h, height)
    x, y = min(max(x, 0), width - w), min(max(y, 0), height - h)
    return x, y, w, h


class MainWindow:
    def __init__(self, path: Path | None = None, config: ReconstructionConfig | None = None,
                 *, settings_path: Path | None = None):
        from planetrecon.gui import settings
        # Explicit engine configurations are isolated unless a preferences file
        # is requested (also keeps scripted/test windows independent).
        self.settings_path = (Path(settings_path) if settings_path is not None else
                              settings.default_path() if config is None else None)
        saved, settings_error = settings.load(self.settings_path) if self.settings_path else ({}, None)
        self.last_directory = saved.get('last_directory', '')
        if not isinstance(self.last_directory, str):
            self.last_directory = ''
        # New interactive jobs use the preferred stacking preset; supplied jobs
        # and saved engine configurations retain their explicit settings.
        self.config = config or ReconstructionConfig(
            device='auto', threads=detected_thread_count(), local_alignment=True, stack_percent=100,
            frame_selection_mode='quality_range')
        self.path = Path(path) if path else None
        self.job: JobHandle | None = None
        # The open capture, read in this process for frame browsing.
        self.frame_source = None
        self.quality_frame_image = None
        self.quality_levels = None
        self.last_result = None
        self.preview = None
        self.input_image = None
        self.input_stride = 1
        self.input_metadata = {}
        self.input_max = None
        self.export_worker = None
        self.closing = False
        self.cancel_started = None
        self._input_received = False
        self._base_cache = None
        self._scaled_cache = None
        self._moon_markers_cache = None
        self._motion_cache = None
        self.auto_levels = True
        self.inspecting = False
        self.started = None
        self.run_stage = None
        # One automatic restart per user request after a CUDA fault (the
        # worker's device context cannot recover; a new worker gets a fresh one).
        self.last_start = None
        self.gpu_retry = None
        self.batch_active = False
        self.batch_items = []
        self.batch_current = None
        self.batch_saving = False
        # Where the running stack will be saved: (path, overwrite, add its result name).
        self.stack_output = None
        self.stack_received = False  # last_result belongs to the running stack, not an earlier one.
        self.stack_saving = False
        self.failed_save = None
        owner = self

        class OwnedWindow(QMainWindow):
            def closeEvent(self, event):
                owner._shutdown()
                if owner.export_worker is not None:
                    owner.closing = True
                    owner.status.setText('Cancelling save; the window will close after the encoder returns.')
                    event.ignore()
                else:
                    event.accept()

        self.window = OwnedWindow()
        self.redraw_timer = QTimer(self.window)
        self.redraw_timer.setSingleShot(True)
        self.redraw_timer.setInterval(0)
        self.redraw_timer.timeout.connect(self._draw)
        self.window.setWindowTitle('PlanetRecon — capture reconstruction')
        self.window.resize(1160, 820)
        root = QWidget()
        layout = QVBoxLayout(root)
        buttons = QHBoxLayout()
        self.open_btn = QPushButton('Open capture…')
        self.preprocess_btn = QPushButton('Preprocess')
        self.preprocess_btn.setToolTip('Measure quality, shape and geometry independently, then save a reusable cache beside the capture. Replaces only this capture’s preprocessing cache; does not reconstruct an image.')
        self.stack_btn = QPushButton('Stack')
        self.stack_btn.setToolTip('Choose where to save the image, then stack; the completed stack is saved there in the format selected below the image. Keep the suggested name and the frames, quality and SNR are added to it, as in Batch; any other name is used as it is. Uses the selected Geometry motion model, alignment points and quality selection. Enables cached screening and local alignment; automatically preprocesses when needed. Choose Motion model None for ordinary stacking.')
        self.batch_btn = QPushButton('Batch…')
        self.batch_btn.setToolTip('Select multiple captures and an output folder, then stack each one as Stack does, with the current settings and export options. Each capture gets its own preprocessing and automatic geometry. Manual overrides apply to every file. Output names include the frames stacked, weighted quality and estimated SNR. Starts fresh stacks; existing output files are preserved.')
        self.cancel_btn = QPushButton('Cancel processing')
        for b, slot in ((self.open_btn, self._choose), (self.preprocess_btn, self._preprocess),
                        (self.batch_btn, self._choose_batch),
                        (self.stack_btn, self._stack), (self.cancel_btn, self._cancel)):
            b.clicked.connect(slot)
            buttons.addWidget(b)
        self.validate_cache = QCheckBox('Validate preprocessing cache')
        self.validate_cache.setChecked(True)
        buttons.addWidget(self.validate_cache)
        buttons.addStretch()
        layout.addLayout(buttons)
        checkpoint_row = QHBoxLayout()
        self.checkpoint_path = QLineEdit()
        self.checkpoint_path.setPlaceholderText('Optional accumulator checkpoint file')
        self.checkpoint_btn = QPushButton('Checkpoint file…')
        self.checkpoint_btn.clicked.connect(self._choose_checkpoint)
        self.resume_check = QCheckBox('Resume this checkpoint')
        checkpoint_row.addWidget(self.checkpoint_path, 1)
        checkpoint_row.addWidget(self.checkpoint_btn)
        checkpoint_row.addWidget(self.resume_check)
        layout.addLayout(checkpoint_row)
        self.source_label = QLabel(str(self.path) if self.path else 'Open a SER or AVI capture')
        self.source_label.setWordWrap(True)
        layout.addWidget(self.source_label)
        self.preprocessing_info = {}
        self.cache_validation = None
        self.preprocessing_label = QLabel('No preprocessing measurements loaded.')
        self.preprocessing_label.setWordWrap(True)
        layout.addWidget(self.preprocessing_label)
        self.quality_plot = QualityPlot()
        self.quality_plot.frameRequested.connect(self._request_quality_frame)
        ser_quality_row = QHBoxLayout()
        self.ser_quality_check = QCheckBox('Export quality >')
        self.ser_min_quality = QLineEdit('0')
        self.ser_min_quality.setMaximumWidth(140)
        self.ser_min_quality.setToolTip('Absolute Kraaikamp-style estimator score, as shown by Absolute quality on the graph. Scientific notation is accepted. Only scores strictly above this value are exported; size and other preprocessing exclusions still apply.')
        self.ser_quality_check.setToolTip('Use an absolute quality score instead of the stacking percentage. The graph colours continue to show the stacking selection.')
        self.ser_export_count = QLabel()
        ser_quality_row.addWidget(self.ser_quality_check)
        ser_quality_row.addWidget(self.ser_min_quality)
        ser_quality_row.addWidget(self.ser_export_count, 1)
        self.quality_plot.layout().addLayout(ser_quality_row)
        ser_row = QHBoxLayout()
        self.export_ser_btn = QPushButton('Export SER…')
        self.export_ser_btn.setToolTip('Save frames above the export quality score, or the green selected frames when that option is off. Requires a SER capture and enabled, validated screening. Original full frames, order and timestamps are retained.')
        self.export_ser_btn.clicked.connect(self._choose_ser_export)
        self.cancel_ser_btn = QPushButton('Cancel export')
        self.cancel_ser_btn.clicked.connect(self._cancel_save)
        self.ser_export_status = QLabel('')
        self.ser_export_status.setWordWrap(True)
        for widget in (self.export_ser_btn, self.cancel_ser_btn, self.ser_export_status):
            ser_row.addWidget(widget)
        ser_row.setStretch(2, 1)
        self.quality_plot.layout().addLayout(ser_row)
        self.batch_status = QPlainTextEdit()
        self.batch_status.setReadOnly(True)
        self.batch_status.setMaximumHeight(160)
        self.batch_status.setToolTip('Batch queue and results. Failed captures are reported here; processing continues with the remaining files. Cancel processing stops the whole queue.')
        self.batch_status.hide()
        layout.addWidget(self.batch_status)
        split = QSplitter()
        self.controls = ConfigControls(self.config, dialog_directory=self._dialog_directory,
                                       remember_directory=self._remember_directory)
        self.controls.fields['stack_percent'].valueChanged.connect(self._refresh_preprocessing)
        self.controls.fields['frame_selection_mode'].currentIndexChanged.connect(self._refresh_preprocessing)
        self.controls.fields['transparency_compensation'].toggled.connect(self._transparency_changed)
        for key in PREPROCESSING_KEYS:
            widget_change_signal(self.controls.fields[key]).connect(self._preprocessing_settings_changed)
        # Surface presets screen the whole frame: switching to or from one changes the cache's meaning.
        self.surface_target = self.controls.configuration_surface_target()
        self.controls.fields['rotation_planet'].currentIndexChanged.connect(self._surface_target_changed)
        # The predicted motion arrows follow the Geometry settings.
        for key in ('geometry_mode', 'field_center_x', 'field_center_y', 'equatorial_radius_px', 'flattening',
                    'pole_pa_rad', 'sub_obs_lat_rad', 'sub_obs_lon0_rad', 'surface_rate_rad_s', 'field_rate_rad_s',
                    'field_angle0_rad', 'reference_epoch_s', 'rotation_planet', 'reverse_rotation',
                    'ring_outer_radius_px'):
            widget_change_signal(self.controls.fields[key]).connect(lambda *_: self.redraw_timer.start())
        self.controls.setMinimumWidth(360)
        self.device = self.controls.fields['device']
        split.addWidget(self.controls)
        right = QWidget()
        body = QVBoxLayout(right)
        toolbar = QHBoxLayout()
        self.view = QComboBox()
        self.view.addItems(['Result', 'Input', 'Coverage', 'Validity', 'Globe coverage', 'Ring coverage'])
        self.channel = QComboBox()
        self.channel.addItems(['RGB / mono', 'R', 'G', 'B'])
        self.zoom = QComboBox()
        self.zoom.addItems(['Fit', '25%', '50%', '100%', '200%', '400%'])
        for widget in (self.view, self.channel, self.zoom):
            toolbar.addWidget(widget)
            widget.currentIndexChanged.connect(self._draw)
        self.motion_check = QCheckBox('Predicted motion')
        self.motion_check.setChecked(True)
        self.motion_check.setToolTip('After preprocessing, draw curved arrows showing the motion the current Geometry '
                                     'settings predict: amber for surface rotation, cyan for field rotation, and a '
                                     'green N toward the north pole (Flip pole turns it round). Check them against '
                                     'the capture before stacking with a motion model.')
        self.motion_check.toggled.connect(self._draw)
        toolbar.addWidget(self.motion_check)
        self.moons_check = QCheckBox('Moons')
        self.moons_check.setChecked(True)
        self.moons_check.setToolTip('Point green arrows at the moons the stack found and stacked on their own '
                                    'positions (Stack moons separately). Shown on the result as soon as the moons '
                                    'are found.')
        self.moons_check.toggled.connect(self._draw)
        toolbar.addWidget(self.moons_check)
        self.whole_frame_btn = QPushButton('Whole frame')
        self.whole_frame_btn.setToolTip('Stack the whole frame again. To stack part of it, drag a box on the '
                                        'Input view: drag its inside to move it, its edges or corners to resize it.')
        self.whole_frame_btn.clicked.connect(lambda: self._set_region(None))
        toolbar.addWidget(self.whole_frame_btn)
        self.recentre_btn = QPushButton('Recentre')
        self.recentre_btn.setToolTip('Move the stacking region back to the centre of the frame, keeping its size.')
        self.recentre_btn.clicked.connect(self._recentre_region)
        toolbar.addWidget(self.recentre_btn)
        body.addLayout(toolbar)
        class ResultCanvas(QScrollArea):
            def resizeEvent(self, event):
                super().resizeEvent(event)
                # Result metadata can resize the canvas without resizing the
                # main window. Fit against the settled layout dimensions.
                owner.redraw_timer.start()
        self.canvas = ResultCanvas()
        self.canvas.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label = QLabel('Run a capture to build an image')
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMouseTracking(True)

        class RegionMouse(QObject):
            """Drag a stacking region on the Input view."""
            def eventFilter(self, watched, event):
                return owner._region_mouse(event)
        self.region_mouse = RegionMouse(self.window)
        self.image_label.installEventFilter(self.region_mouse)
        self.canvas.setWidget(self.image_label)
        body.addWidget(self.canvas, 1)
        levels = QHBoxLayout()
        self.black = QDoubleSpinBox()
        self.white = QDoubleSpinBox()
        for edit in (self.black, self.white):
            edit.setRange(-1e12, 1e12)
            edit.setDecimals(5)
            edit.valueChanged.connect(self._draw)
        self.white.setValue(1.)
        levels.addWidget(QLabel('Display black'))
        levels.addWidget(self.black)
        levels.addWidget(QLabel('white'))
        levels.addWidget(self.white)
        fit = QPushButton('Fit levels')
        fit.setToolTip('Set display black to the first percentile and white to 1.43 times the brightest valid pixel, capped at the capture range. Changes viewing levels; TIFF32 can use these levels for reversible linear scaling.')
        fit.clicked.connect(self._fit_levels)
        levels.addWidget(fit)
        body.addLayout(levels)
        self.histogram = QLabel('Display is linear; magenta marks incomplete sample support.')
        self.histogram.setWordWrap(True)
        body.addWidget(self.histogram)
        self.result_label = QLabel('No scientific result yet')
        self.result_label.setWordWrap(True)
        body.addWidget(self.result_label)
        self.warnings = QLabel('')
        self.warnings.setWordWrap(True)
        body.addWidget(self.warnings)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setMaximumHeight(105)
        self.details.setPlaceholderText('Source metadata, result provenance and warnings')
        body.addWidget(self.details)
        save_row = QHBoxLayout()
        self.encoding = QComboBox()
        self.encoding.addItems(['tiff32', 'tiff16', 'png16', 'tiff32_raw'])
        self.save_black = QLineEdit()
        self.save_black.setPlaceholderText('Black (display black if empty)')
        self.save_white = QLineEdit()
        self.save_white.setPlaceholderText('White (display white if empty)')
        self.save_gamma = QLineEdit()
        self.save_gamma.setPlaceholderText('Display gamma (optional)')
        self.save_coverage = QCheckBox('Coverage TIFF')
        self.cancel_save_btn = QPushButton('Cancel save')
        self.cancel_save_btn.clicked.connect(self._cancel_save)
        for widget in (self.encoding, self.save_black, self.save_white, self.save_gamma, self.save_coverage,
                       self.cancel_save_btn):
            save_row.addWidget(widget)
        body.addLayout(save_row)
        ims_row = QHBoxLayout()
        self.save_ims = QCheckBox('WinJUPOS .ims with stack')
        self.ims_site = QLineEdit()
        self.ims_site.setPlaceholderText('Site: longitude, latitude (optional)')
        self.cached_ims_btn = QPushButton('Save .ims from preprocessing…')
        self.cached_ims_btn.clicked.connect(self._save_cached_ims)
        for widget in (self.save_ims, self.ims_site, self.cached_ims_btn):
            ims_row.addWidget(widget)
        body.addLayout(ims_row)
        self.save_status = QLabel('Stack asks where to save the image, then saves it when complete. TIFF32 uses reversible levels and a colour profile matching the preview; tiff32_raw keeps original units. Blank black/white boxes use the display levels fitted to the completed stack.')
        self.save_status.setWordWrap(True)
        body.addWidget(self.save_status)
        self.encoding.currentIndexChanged.connect(self._export_options)
        self.preview_tabs = QTabWidget()
        self.preview_tabs.addTab(right, 'Image')
        self.preview_tabs.addTab(self.quality_plot, 'Frame quality')
        split.addWidget(self.preview_tabs)
        split.setSizes([380, 780])
        layout.addWidget(split, 1)
        self.progress = QProgressBar()
        layout.addWidget(self.progress)
        self.run_device = QLabel('No processing run started')
        self.run_device.setWordWrap(True)
        layout.addWidget(self.run_device)
        self.status = QLabel('idle')
        self.error = QLabel('')
        self.error.setWordWrap(True)
        self.error.setTextFormat(Qt.PlainText)
        self.error.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard)
        self.error.setStyleSheet('color: #bb3333; font-weight: bold')
        layout.addWidget(self.status)
        layout.addWidget(self.error)
        self.window.setCentralWidget(root)
        tips = {
            self.open_btn: 'Open a SER or AVI capture. Existing preprocessing is loaded to display the input preview and frame quality; it is validated against the capture when Stack or SER export uses it. Use Preprocess for new measurements or Stack to process.',
            self.cancel_btn: 'Request cancellation of processing. The last received result remains available for viewing and saving.',
            self.checkpoint_btn: 'Choose the NPZ file used to save accumulator progress after each batch. To resume, choose an existing file and enable Resume.',
            self.checkpoint_path: 'Optional accumulator checkpoint path. Progress is saved here during processing; leave blank to disable checkpoints.',
            self.validate_cache: CACHE_VALIDATION_HELP,
            self.resume_check: 'Continue from the selected accumulator checkpoint. The capture and processing settings must match the saved run.',
            self.view: 'Choose the reconstructed result, input preview, accumulation weights, validity mask or Saturn layer coverage.',
            self.channel: 'Display all colour channels together, or inspect only red, green or blue. This does not change the exported channels.',
            self.zoom: 'Fit the preview to the window or choose a display zoom. This does not resize the saved full-resolution result.',
            self.black: 'Intensity mapped to black in the display. Also used for integer export when its black box is empty.',
            self.white: 'Intensity mapped to white in the display. Also used for integer export when its white box is empty.',
            self.encoding: 'TIFF32 scales black/white to 0/1 without clipping and embeds an sRGB display profile to match the preview in GIMP and other editors. TIFF32_raw preserves original camera units and may display overexposed. Integer TIFF/PNG maps levels into 16-bit values.',
            self.save_black: 'Intensity mapped to zero in TIFF32 or integer PNG/TIFF. Leave blank to use display black. Ignored for TIFF32_raw.',
            self.save_white: 'Intensity mapped to 1 in TIFF32 or 65535 in integer PNG/TIFF. Leave blank to use display white. Ignored for TIFF32_raw.',
            self.save_gamma: 'Optional display gamma for integer export. Leave blank for linear output. Ignored for float TIFF.',
            self.save_coverage: 'Also write a debug companion TIFF (image.<id>.coverage.tif) holding validity, accumulation coverage and layer coverage planes.',
            self.save_ims: 'Stack and Batch also save WinJUPOS image measurements (image name.ims) beside each image: centre, radius and time, and Saturn’s rotation, measured on the stack itself. Other planets use the Geometry pole angle; for Saturn it chooses which end is north. An existing .ims is never replaced. Needs a planet preset and a measurable limb.',
            self.ims_site: 'Observing site written to .ims files: longitude, latitude in degrees, east and north positive. Blank writes 0, 0.',
            self.cached_ims_btn: 'Save WinJUPOS image measurements from this capture’s cached preprocessing, without stacking. They describe the capture’s own frames at its midpoint (whole-frame pixels), not a stacked image, which is centred differently.',
            self.cancel_save_btn: 'Request cancellation of the active export. Cancellation can wait for the current encoding operation to finish.',
        }
        for widget, tip in tips.items():
            widget.setToolTip(tip)
        self.timer = QTimer(self.window)
        self.timer.setInterval(200)
        self.timer.timeout.connect(self._poll)
        if saved:
            try:
                self.controls.restore_settings(saved['controls'])
                quality_settings = saved.get('quality_plot', {})
                if not isinstance(quality_settings, dict):
                    quality_settings = {}
                for key in ('absolute', 'log'):
                    value = quality_settings.get(key)
                    if isinstance(value, bool):
                        getattr(self.quality_plot, f'{key}_control').setChecked(value)
                ser_settings = saved.get('ser_export', {})
                if isinstance(ser_settings, dict):
                    if isinstance(ser_settings.get('minimum_quality'), str):
                        self.ser_min_quality.setText(ser_settings['minimum_quality'])
                    if isinstance(ser_settings.get('use_quality'), bool):
                        self.ser_quality_check.setChecked(ser_settings['use_quality'])
                if isinstance(saved.get('validate_cache'), bool):
                    self.validate_cache.setChecked(saved['validate_cache'])
                last_path = saved.get('capture')
                # Restore preferences, but only open a capture explicitly chosen
                # by the user (or supplied as a launch argument).
                if self.path is None or str(self.path) != last_path:
                    self.controls.reset_geometry()
                else:
                    self.controls.capture_planet_path = str(self.path)
                for key in ('encoding', 'zoom', 'channel'):
                    value = saved.get(key)
                    if isinstance(value, str):
                        getattr(self, key).setCurrentText(value)
                for key in ('save_black', 'save_white', 'save_gamma'):
                    value = saved.get(key)
                    if isinstance(value, str):
                        getattr(self, key).setText(value)
                if isinstance(saved.get('save_coverage'), bool):
                    self.save_coverage.setChecked(saved['save_coverage'])
                if isinstance(saved.get('save_ims'), bool):
                    self.save_ims.setChecked(saved['save_ims'])
                if isinstance(saved.get('ims_site'), str):
                    self.ims_site.setText(saved['ims_site'])
            except (KeyError, TypeError, ValueError) as exc:
                settings_error = f'Could not fully restore settings: {exc}'
        if self.path is not None:
            self.source_label.setText(str(self.path))
        if settings_error:
            self.error.setText(settings_error)
        self.settings_timer = QTimer(self.window)
        self.settings_timer.setSingleShot(True)
        self.settings_timer.setInterval(500)
        self.settings_timer.timeout.connect(self._save_settings)
        for edit in (*self.controls.fields.values(), self.encoding, self.zoom, self.channel,
                     self.save_black, self.save_white, self.save_gamma, self.save_coverage,
                     self.save_ims, self.ims_site, self.ser_quality_check, self.ser_min_quality, self.validate_cache,
                     self.quality_plot.absolute_control, self.quality_plot.log_control):
            widget_change_signal(edit).connect(lambda *_: self.settings_timer.start())
        self.ser_quality_check.toggled.connect(self._ser_export_buttons)
        self.ser_min_quality.textChanged.connect(self._ser_export_buttons)
        self._export_options()
        # The region the displayed preprocessing belongs to; edits move it on commit.
        self.applied_region = None
        self.region_placed = True  # False once the control's region could not be placed.
        self.region_drag = None
        self.region_grab = None
        self.controls.fields['region'].editingFinished.connect(self._region_changed)
        self._buttons()
        if self.path is not None:
            self._capture_ready()

    def show(self):
        self.window.show()

    def _save_settings(self):
        if self.settings_path is None or self.batch_active:
            return
        from planetrecon.gui import settings
        try:
            settings.save(self.settings_path, dict(
                controls=self.controls.settings_state(),
                quality_plot=dict(absolute=self.quality_plot.absolute_control.isChecked(),
                                  log=self.quality_plot.log_control.isChecked()),
                ser_export=dict(use_quality=self.ser_quality_check.isChecked(),
                                minimum_quality=self.ser_min_quality.text()),
                validate_cache=self.validate_cache.isChecked(),
                capture=str(self.path) if self.path else None,
                last_directory=self.last_directory,
                encoding=self.encoding.currentText(), zoom=self.zoom.currentText(),
                channel=self.channel.currentText(), save_black=self.save_black.text(),
                save_white=self.save_white.text(), save_gamma=self.save_gamma.text(),
                save_coverage=self.save_coverage.isChecked(),
                save_ims=self.save_ims.isChecked(), ims_site=self.ims_site.text()))
        except (OSError, ValueError) as exc:
            self.error.setText(f'Could not save settings: {exc}')

    def _dialog_directory(self):
        return dialog_directory(self.last_directory, self.path)

    def _remember_directory(self, directory):
        self.last_directory = str(Path(directory).absolute())
        self._save_settings()

    def _buttons(self):
        processing = self.job is not None or self.run_stage is not None or self.batch_active or self.batch_saving
        busy = processing or self.export_worker is not None
        self.quality_plot.set_browsing_enabled(not busy and not self.closing)
        self.open_btn.setEnabled(not busy and not self.closing)
        self.batch_btn.setEnabled(not busy and not self.closing)
        self.preprocess_btn.setEnabled(not busy and self.path is not None and not self.closing)
        self.stack_btn.setEnabled(not busy and self.path is not None and not self.closing)
        self.controls.setEnabled(not busy and not self.closing)
        for control in (self.checkpoint_path, self.checkpoint_btn, self.resume_check, self.validate_cache):
            control.setEnabled(not busy and not self.closing)
        self.cancel_btn.setEnabled(processing and self.cancel_started is None)
        self.cancel_save_btn.setEnabled(self.export_worker is not None)
        self._ser_export_buttons()
        self._region_buttons()
        # The chosen destination and its extension belong to these settings.
        export_fixed = self.batch_active or self.batch_saving or self.stack_output is not None
        for edit in (self.encoding, self.save_black, self.save_white, self.save_gamma, self.save_coverage,
                     self.save_ims, self.ims_site):
            edit.setEnabled(not export_fixed)
        if not export_fixed:
            self._export_options()

    def _choose_batch(self):
        names, _ = QFileDialog.getOpenFileNames(self.window, 'Choose batch captures', self._dialog_directory(),
                                                CAPTURE_FILTER)
        if not names:
            return
        self._remember_directory(Path(names[-1]).parent)
        folder = QFileDialog.getExistingDirectory(self.window, 'Batch output folder', self._dialog_directory())
        if folder:
            self._remember_directory(folder)
            self.start_batch(names, folder)

    def start_batch(self, paths, directory):
        if self.job is not None or self.run_stage is not None or self.export_worker is not None or self.batch_active or self.closing:
            return False
        from planetrecon.gui.batch import make_queue
        try:
            self._stacking_controls()  # Batch stacks each capture exactly as Stack does.
            self.controls.configuration()  # Validate typed settings before accepting the queue.
            self._export_config()
            self._check_ims_site()
            items = make_queue(paths, directory, self.encoding.currentText())
        except (ValueError, TypeError, OSError) as exc:
            self.error.setText(str(exc))
            return False
        self.batch_controls = self.controls.settings_state()
        self.batch_items = items
        self.batch_active = True
        self.batch_current = None
        self.batch_saving = False
        self.checkpoint_path.clear()
        self.resume_check.setChecked(False)
        self.batch_status.show()
        self._next_batch()
        return True

    def _batch_display(self):
        self.batch_status.setPlainText('\n'.join(
            f'{i + 1}/{len(self.batch_items)} · {item.status} · {item.source}'
            + (f' → {item.output}' if item.status == 'saved' else '')
            + (f' · {item.detail}' if item.detail else '')
            + (f'\n    Stack quality: {item.quality}' if item.quality else '')
            for i, item in enumerate(self.batch_items)))

    def _next_batch(self):
        if not self.batch_active or self.closing:
            return
        item = next((i for i in self.batch_items if i.status == 'queued'), None)
        self.batch_current = item
        if item is None:
            self.batch_active = False
            saved = sum(i.status == 'saved' for i in self.batch_items)
            failed = sum(i.status == 'failed' for i in self.batch_items)
            self.status.setText(f'Batch complete: {saved} saved, {failed} failed. See the queue for output paths and errors.')
            self._save_settings()
            self._buttons()
            return
        # Each file starts from the user's chosen controls with its own calculated geometry: of the
        # geometry, only Flip pole and the preset's rotation direction carry forward.
        self.controls.restore_settings(self.batch_controls)
        self.controls.reset_geometry()
        self.preprocessing_info = {}
        self._refresh_preprocessing()
        self.path = item.source
        self._clear_quality_preview()
        self.input_image = None
        self.input_stride = 1
        self.input_metadata = {}
        self.input_max = None
        self._forget_result('No scientific result yet for this batch capture')
        self.source_label.setText(str(self.path))
        item.status = 'processing'
        self._batch_display()
        self._run()

    def _processing_done(self, kind):
        """A Stack or batch run ended: save its completed image. Partial stacks are never saved."""
        if self.batch_active:
            self._batch_processing_done(kind)
        elif (self.stack_output is not None and not self.closing and kind == 'completed'
                and self.stack_received and not self.last_result.incomplete):
            output, self.stack_output = self.stack_output, None
            self._save_stack(*output)
        else:
            self._drop_stack_output()

    def _drop_stack_output(self):
        if self.stack_output is not None:
            self.stack_output = None
            self.save_status.setText('Nothing was saved: the stack did not complete.')

    def _batch_processing_done(self, kind):
        if not self.batch_active or self.batch_current is None:
            return
        item = self.batch_current
        if kind == 'completed' and self.last_result is not None and not self.last_result.incomplete:
            item.quality = stack_quality_text(self.last_result)
            from planetrecon.gui.batch import result_output
            item.output = result_output(item.output, self.last_result.provenance,
                                        {other.output for other in self.batch_items if other is not item})
            try:
                self.view.setCurrentText('Result')
                self._fit_levels()  # Each capture's final full-resolution range.
                cfg = self._export_config()
                self.batch_saving = True
                if self.save_result(item.output, cfg):
                    item.status = 'saving'
                    self._batch_display()
                    return
                raise ValueError('The batch result could not be saved')
            except (ValueError, TypeError, OSError) as exc:
                self.batch_saving = False
                item.detail = str(exc)
        else:
            item.detail = self.error.text() or 'No complete result was produced'
        item.status = 'failed'
        self._batch_display()
        QTimer.singleShot(0, self._next_batch)

    def _stop_batch(self):
        self.batch_active = False
        for item in self.batch_items:
            if item.status in ('queued', 'processing'):
                item.status = 'cancelled'
        if self.batch_items:
            self._batch_display()

    def _forget_result(self, text='No scientific result yet'):
        """Drop the displayed stack (Result, Validity and Coverage views show nothing)."""
        self.last_result = None
        self.preview = None
        self.result_label.setText(text)

    def _clear_batch(self):
        """Forget a finished or stopped queue so it is not shown with another capture."""
        if self.batch_active or self.batch_saving:
            return
        self.batch_items = []
        self.batch_current = None
        self.batch_status.clear()
        self.batch_status.hide()

    def _choose(self):
        names, _ = QFileDialog.getOpenFileNames(
            self.window, 'Open capture (several captures of one target stack as a set)', self._dialog_directory(),
            CAPTURE_FILTER)
        name = self.open_captures(names) if names else None
        if name:
            self._clear_batch()
            self.controls.reset_geometry()
            self.preprocessing_info = {}
            self._refresh_preprocessing()
            self.path = Path(name)
            self.last_directory = str(self.path.absolute().parent)
            self.checkpoint_path.clear()
            self.resume_check.setChecked(False)
            self.source_label.setText(str(self.path))
            self.input_image = None
            self.input_stride = 1
            self.input_metadata = {}
            self.input_max = None
            # Another capture: the previous stack is not this capture's result.
            self._forget_result()
            self.view.blockSignals(True)
            self.view.setCurrentText('Input')
            self.view.blockSignals(False)
            self._capture_ready()
            self._save_settings()
            self._draw()
            self._buttons()

    def open_captures(self, names):
        """The path to open for the chosen files: the capture itself, or a capture set of several."""
        if len(names) == 1:
            return names[0]
        from planetrecon.io.capture_set import capture_set_for
        try:
            cfg = self.controls.configuration()
            path = capture_set_for(names, bayer_override=cfg.bayer_override,
                                   endian_override=cfg.endian_override, endian_convention=cfg.endian_convention)
        except (OSError, ValueError, TypeError) as exc:
            self.error.setText(f'Capture set: {exc}')
            return None
        self.status.setText(f'Opened {len(names)} captures as the capture set {path.name}.')
        return str(path)

    def _capture_ready(self):
        """Load the first frame and any cached measurements without starting a stack."""
        self._clear_quality_preview()
        self.quality_plot.set_frame_count(0)
        self.controls.suggest_capture_planet(self.path)
        from planetrecon.pipeline.preprocess_cache import cache_path_for
        try:
            self._place_region()
            cached = cache_path_for(self.path, self.applied_region).is_file()
        except (OSError, ValueError, TypeError) as exc:
            # Show the capture, so the region can be changed; processing refuses it until then.
            self.applied_region = self.controls.region_frame = None
            self.controls.show_region_offset()
            self.error.setText(str(exc))
            cached = False
        self.preprocessing_info = (
            {'status': 'unverified', 'reason': 'Loading cached preprocessing.'}
            if cached else
            {'status': 'missing', 'reason': 'No preprocessing cache. Preprocessing starts when Stack is clicked, or when requested with Preprocess.'})
        self._refresh_preprocessing()
        # The first captured frame always replaces the previous capture's image.
        if cached:
            # Display only: processing workflows validate the cache when they use it.
            self.gpu_retry = None
            self._start(inspect_only=True, verify_cache=False)
        else:
            self._load_first_frame()

    def _load_first_frame(self):
        """Without a cache there is nothing to validate: read the first frame and the capture's
        metadata here, as frame browsing does, leaving Preprocess and Stack available."""
        from planetrecon.geometry.pose import capture_timing
        try:
            self.config = self.controls.configuration()
            payload = self._read_quality_frame(0)
            source = self.frame_source
            payload.update(source_metadata=source.metadata().as_dict(),
                           capture_timing=capture_timing(source, cadence_s=self.config.cadence_s))
            self._set_input(payload, draw=False)
        except (OSError, ValueError, TypeError, IndexError, KeyError) as exc:
            self._stop_frame_preview()
            self.error.setText(f'Could not read the first frame of {self.path.name}: {exc}')
            self.status.setText('Capture selected. Click Preprocess to measure frame quality, or Stack to process.')
            return
        self.view.blockSignals(True)
        self.view.setCurrentText('Input')
        self.view.blockSignals(False)
        self.details.setPlainText(json.dumps(payload['source_metadata'], indent=2))
        self._fit_levels()
        self.status.setText('First frame loaded; browse any frame under Frame quality. Click Preprocess to '
                            'measure frame quality, or Stack to process.')

    def _preprocess(self):
        self.gpu_retry = None
        self._start(inspect_only=False, preprocess_only=True)

    def _choose_checkpoint(self):
        name, _ = QFileDialog.getSaveFileName(self.window, 'Accumulator checkpoint',
                                             self.checkpoint_path.text() or self._dialog_directory(), 'NumPy state (*.npz)')
        if name:
            self.checkpoint_path.setText(name)
            self._remember_directory(Path(name).parent)

    def _stack(self):
        """Choose where to save the image, then stack and save it there."""
        if (self.job is not None or self.run_stage is not None or self.export_worker is not None
                or self.path is None or self.closing):
            return
        self._stacking_controls()
        try:  # Refuse bad settings before asking, not after a long stack.
            self._place_region()
            self.controls.configuration()
            self._check_export_settings()
        except (ValueError, TypeError, OSError) as exc:
            self.error.setText(str(exc))
            return
        suggested = Path(self._dialog_directory()) / (self.path.stem + '-planetrecon' + self._export_extension())
        chosen = self._choose_output('Save stacked image as', suggested)
        if chosen is None:
            self.status.setText('Stack not started: no output file was chosen.')
            return
        path, overwrite = chosen
        # The suggested name gains what only the finished stack knows, as Batch's do. A name
        # the user chose, or a file they agreed to replace, is written exactly.
        named = path.name == suggested.name and not overwrite
        self.stack_output = (path, overwrite, named)
        self.stack_received = False
        self.save_status.setText(f'The completed stack will be saved to {path}' + (
            ', with its frames, quality and SNR added to the name.' if named else '.'))
        self._run()

    def _stacking_controls(self):
        """Stack and Batch always use cached screening and local alignment."""
        from dataclasses import replace
        self.controls.base = replace(self.controls.base, frame_preselection=True, local_alignment=True)

    def _run(self):
        """Start a job with the current controls; the user entry point is Stack (Run is deprecated)."""
        if self.job is not None or self.run_stage is not None or self.path is None or self.closing:
            return
        # Resume must use exactly the saved configuration/cache. A fresh run
        # refreshes cache/geometry metadata; unchanged inputs reuse the session's
        # full validation instead of scanning the capture again.
        self.run_stage = 'stack' if self.resume_check.isChecked() else 'inspect'
        self.gpu_retry = None
        self._start(inspect_only=self.run_stage == 'inspect')

    def _advance_run(self, kind):
        stage = self.run_stage
        if kind != 'completed' or stage == 'stack' or self.closing:
            self.run_stage = None
            self._processing_done(kind)
            self._buttons()
            return
        if stage == 'inspect':
            info = self.preprocessing_info
            geometry = self.controls.fields['geometry_mode'].currentData() != 'none'
            try:
                missing = self.controls.configuration().missing_motion_parameters()
            except (ValueError, TypeError) as exc:
                self.error.setText(str(exc))
                self.run_stage = None
                self._processing_done('error')
                self._buttons()
                return
            needs_geometry = geometry and (
                not info.get('geometry_estimate', {}).get('applicable', True)
                or bool(set(missing) - {'sub_obs_lat_rad'}))
            self.run_stage = ('preprocess' if info.get('status') != 'ready' or needs_geometry
                              else 'stack')
        else:
            self.run_stage = 'stack'
        self._start(inspect_only=False, preprocess_only=self.run_stage == 'preprocess')

    def _start(self, inspect_only, preprocess_only=False, verify_cache=None):
        """verify_cache None follows Validate preprocessing cache; opening a capture passes False."""
        if self.job is not None or self.path is None or self.closing:
            return
        if verify_cache is None:
            verify_cache = self.validate_cache.isChecked()
        self._stop_frame_preview()
        try:
            if not self.resume_check.isChecked():
                self.controls.suggest_capture_planet(self.path)
            self._place_region()
            cfg = self.controls.configuration()
            checkpoint_options = {}
            if not inspect_only and not preprocess_only:
                missing = cfg.missing_motion_parameters()
                missing.pop('sub_obs_lat_rad', None)  # Worker resolves automatic SER viewing geometry.
                if missing:
                    edit = self.controls.fields[next(iter(missing))]
                    for tab in range(self.controls.count()):
                        if self.controls.widget(tab).isAncestorOf(edit):
                            self.controls.setCurrentIndex(tab)
                            break
                    edit.setFocus()
                    edit.selectAll()
                    cfg.require_motion_parameters(self.preprocessing_info, allow_auto_latitude=True)
                path = self.checkpoint_path.text().strip()
                if self.resume_check.isChecked() and not path:
                    raise ValueError('Select an accumulator checkpoint to resume')
                if path:
                    checkpoint_options['state_checkpoint'] = Path(path)
                    if self.resume_check.isChecked():
                        checkpoint_options['resume_from'] = Path(path)
            if preprocess_only:
                handle = start_stack_job(self.path, cfg, preprocess_only=True,
                    cache_validation=self.cache_validation, verify_cache=verify_cache,
                    auto_output_epoch=not self.checkpoint_path.text().strip())
            else:
                handle = (start_stack_job(self.path, cfg, inspect_only=True,
                    cache_validation=self.cache_validation, verify_cache=verify_cache,
                    auto_output_epoch=not self.checkpoint_path.text().strip() and self.controls.wants_midpoint_epoch()) if inspect_only
                          else start_stack_job(self.path, cfg, emit_previews=False,
                              cache_validation=self.cache_validation, verify_cache=verify_cache,
                              **checkpoint_options))
        except (ValueError, TypeError, OSError) as exc:
            self.error.setText(str(exc))
            self.run_stage = None
            self._processing_done('error')
            self._buttons()
            return
        self.config = cfg
        self._save_settings()
        self.job = handle
        self.last_start = (inspect_only, preprocess_only, verify_cache)
        handle.snapshot_request.set()
        self.inspecting = inspect_only or preprocess_only
        self.cancel_started = None
        self.started = time.monotonic()
        self._input_received = False
        self.auto_levels = not self.inspecting
        self.error.clear()
        self.warnings.clear()
        self.run_device.setText('Preparing input preview and frame quality' if self.inspecting and self.run_stage is None
                                else f'Run requested {cfg.device.upper()} · preparing input; backend pending')
        self.details.setPlainText(json.dumps({'current_run_config': cfg.to_dict(),
                                             'inspect_only': inspect_only}, indent=2))
        if self.last_result is not None and not self.result_label.text().startswith('Previous result'):
            self.result_label.setText('Previous result (retained until this run produces an image):\n'
                                      + self.result_label.text())
        self.progress.setRange(0, 0)
        self.status.setText(f'Opening {self.path.name} on {cfg.device}')
        self.timer.start()
        self._buttons()

    def _cancel(self):
        self._stop_batch()
        if self.batch_saving:
            self._cancel_save()
        self.run_stage = None
        self._drop_stack_output()
        if self.job is not None and self.cancel_started is None:
            self.cancel_started = time.monotonic()
            self.job.cancel_event.set()
            self.status.setText('Cancelling processing; last received result remains available.')
        self._buttons()

    def _set_input(self, payload, *, draw=True):
        self.input_image = payload['input_image']
        self.input_stride = int(payload.get('input_stride', 1))
        meta = payload['source_metadata']
        self.input_metadata = meta
        self.quality_plot.set_frame_count(meta.get('n_frames', 0))
        exposure = meta.get('extras', {}).get('exposure_s', {}).get('value')
        self.controls.fields['exposure_s'].setPlaceholderText(
            f'Automatic: {exposure:.6g} s' if exposure is not None else 'No recorded exposure')

        if 'preprocessing_cache' in payload:
            self._set_preprocessing(payload['preprocessing_cache'], replace_manual=self._fresh_preprocessing(payload))
        self.input_max = payload.get('input_max')
        self.quality_levels = compute_display_levels(self.input_image, meta, self.input_max)
        self._display_quality_frame(payload)
        timing = payload.get('capture_timing', meta.get('extras', {}).get('capture_timing', {}).get('value', {}))
        duration = (f"{timing['duration_s']:.6g} s ({timing.get('origin', 'measured')})"
                    if timing.get('status') == 'available' else 'unavailable')
        self.source_label.setText(f"{meta['path']} · {meta['width']}×{meta['height']} · "
                                  f"{meta['n_frames']} frames · {meta['color_mode']} · "
                                  f"{meta['bit_depth']} bit · duration: {duration} · "
                                  f"recorded exposure: {str(exposure) + ' s' if exposure is not None else 'unavailable'} · "
                                  f"input view: {payload['input_view']}")
        if self.inspecting:
            self.view.blockSignals(True)
            self.view.setCurrentText('Input')
            self.view.blockSignals(False)
            self.details.setPlainText(json.dumps(meta, indent=2))
            self._fit_levels(draw=draw)
        elif draw:
            self._draw()

    def _display_quality_frame(self, payload):
        self.quality_frame_image = payload['input_image']
        black, white = self.quality_levels or (None, None)
        self.quality_plot.set_frame_preview(payload.get('input_frame_index', 0),
            _to_qimage(self.quality_frame_image, black, white))

    def _request_quality_frame(self, index):
        if (self.path is None or self.job is not None or self.run_stage is not None
                or self.batch_active or self.closing or not 0 <= index < self.quality_plot.frame_count):
            return
        try:
            payload = self._read_quality_frame(index)
        except (OSError, ValueError, IndexError, TypeError) as exc:
            self._stop_frame_preview()
            self.quality_plot.clear_preview()
            self.quality_plot.frame_label.setText(f'Could not load frame {index + 1:,}: {exc}')
            return
        self._display_quality_frame(payload)

    def _read_quality_frame(self, index):
        """One short read in this process keeps browsing immediate, with the capture
        interpretation of the job that loaded the displayed input."""
        if self.frame_source is None:
            from planetrecon.io.source import open_source
            cfg = self.config
            self.frame_source = open_source(self.path, endian_convention=cfg.endian_convention,
                                            endian_override=cfg.endian_override, bayer_override=cfg.bayer_override,
                                            recover_complete_frames=cfg.recover_complete_frames)
        from planetrecon.jobs import input_frame_preview
        return input_frame_preview(self.frame_source, int(index))

    def _stop_frame_preview(self):
        if self.frame_source is not None:
            self.frame_source.close()
            self.frame_source = None

    def _clear_quality_preview(self):
        self._stop_frame_preview()
        self.quality_frame_image = None
        self.quality_levels = None
        self.quality_plot.clear_preview()

    def _refresh_preprocessing(self, checked=None):
        info = self.preprocessing_info
        self.quality_plot.set_report(
            info, self.controls.fields['stack_percent'].value(),
            self.controls.fields['frame_selection_mode'].currentData(), True)
        if info.get('status') == 'ready':
            usage = ('Will use cache' if info.get('verified') is not False else
                     'Will validate and use cache' if self.validate_cache.isChecked() else
                     'Will use cache without validation')
            percent = self.controls.fields['stack_percent'].value()
            mode = self.controls.fields['frame_selection_mode'].currentData()
            if percent == 100:
                selection_text = f" Next run: all {info['accepted']} screened frames."
            elif mode == 'frame_count':
                selected = (info['accepted'] * percent + 99) // 100
                selection_text = f' Next run: best {percent}% by count = {selected} screened frames.'
            elif 'quality_range' in info:
                quality = info['quality_range']
                selected = quality['retained_counts'][percent - 1]
                low, high = quality['minimum'], quality['maximum']
                cutoff = None if low is None else low + (high - low) * (1 - percent / 100.)
                threshold = (f'quality > {cutoff:.6g}' if low is not None and low != high
                             else 'flat or unavailable quality range; no additional exclusions')
                fraction = 100 * selected / max(1, info['n_total'])
                selection_text = (f' Next run: upper {percent}% of quality range ({threshold}): '
                                  f'{selected} frames ({fraction:.1f}% of capture).')
            else:
                selection_text = ' Reload the capture or Preprocess to refresh quality-range counts.'
            selection_text += ' Before registration rejection.'
            self.preprocessing_label.setText(
                f"{usage}: {info['quality']} quality / {info['shape']} shape exclusions "
                f"({info['quality_shape_overlap']} overlap), {info['other']} other; "
                f"{info['excluded']} excluded total, {info['accepted']}/{info['n_total']} retained. "
                f"Best reference frame (from 0): {info.get('best_reference_index', 'unavailable')}.{selection_text}")
        else:
            reason = info.get('reason', 'No preprocessing cache. Stack will preprocess automatically, or use Preprocess separately.')
            if self.controls.fields['stack_percent'].value() < 100:
                reason += ' Stack will create a matching cache before selecting frames.'
            self.preprocessing_label.setText(reason)
        self._ser_export_buttons()

    def _ser_export_buttons(self, *_):
        ready = (self.path is not None and self.path.suffix.lower() == '.ser'
                 and self.preprocessing_info.get('status') == 'ready'
                 and bool(self.preprocessing_info.get('digest'))
                 and self.quality_plot.selection is not None)
        idle = (self.job is None and self.run_stage is None and not self.batch_active
                and self.export_worker is None and not self.closing)
        count = 0
        if ready:
            try:
                if self.ser_quality_check.isChecked():
                    mask = export_frame_mask(self.quality_plot.selection, self.quality_plot.percent,
                        self.quality_plot.mode, self.ser_min_quality.text())
                else:
                    mask = self.quality_plot.selected
                count = int(mask.sum())
                self.ser_export_count.setText(f'Export: {count:,}/{len(mask):,} frames')
            except ValueError as exc:
                self.ser_export_count.setText(str(exc))
        else:
            self.ser_export_count.setText('')
        self.cached_ims_btn.setEnabled(idle and self.path is not None
                                       and self.preprocessing_info.get('status') == 'ready')
        self.ser_quality_check.setEnabled(idle)
        self.ser_min_quality.setEnabled(idle and self.ser_quality_check.isChecked())
        self.export_ser_btn.setEnabled(bool(ready and idle and count))
        self.cancel_ser_btn.setEnabled(isinstance(self.export_worker, SERExportWorker))

    def _transparency_changed(self, checked=None):
        """Compensation rescores the cached measurements; reload the graph and counts."""
        if self.path is None or self.closing:
            return
        if self.job is not None or self.run_stage is not None or self.batch_active:
            self._preprocessing_settings_changed()
        else:
            self._capture_ready()

    def _surface_target_changed(self, value=None):
        surface = self.controls.configuration_surface_target()
        if surface != self.surface_target:
            self.surface_target = surface
            self._preprocessing_settings_changed()

    def _preprocessing_settings_changed(self, value=None):
        if self.preprocessing_info.get('status') == 'ready':
            self._clear_quality_preview()
            self.preprocessing_info = {'status': 'unverified',
                'reason': 'Input/calibration settings changed. Reload the capture to check the cache, or Preprocess again.'}
            self.controls.clear_geometry_estimate()
            self._refresh_preprocessing()

    def _fresh_preprocessing(self, payload):
        """Whether completed preprocessing replaces manual geometry: only when Preprocess was asked for.

        Stack and Batch preprocess first when the cache or geometry needs it; that
        run keeps manual values (such as a pole flip) for the stack it precedes.
        """
        return bool(payload.get('preprocessing_completed', False)) and self.run_stage is None

    def _set_preprocessing(self, info, *, replace_manual=False):
        # Stack snapshots contain only the compact report. Retain the plot from
        # inspection/preprocessing only while its validated cache identity matches.
        previous = self.preprocessing_info
        if (info.get('status') == previous.get('status') == 'ready'
                and info.get('digest') and info['digest'] == previous.get('digest')
                and 'frame_quality' not in info and 'frame_quality' in previous):
            info = {**info, 'frame_quality': previous['frame_quality']}
        if info.get('status') != 'disabled' or self.preprocessing_info.get('status') != 'ready':
            self.preprocessing_info = info
        self._refresh_preprocessing()
        if ('frame_quality' in info and info['frame_quality'] is not previous.get('frame_quality')
                and self.run_stage is None and not self.batch_active):
            self.preview_tabs.setCurrentWidget(self.quality_plot)
        if info.get('status') == 'ready':
            self.controls.prefill_output_epoch(info.get('timing', {}),
                                              allow_prefill=not self.checkpoint_path.text().strip(),
                                              replace_manual=replace_manual)
            self.controls.prefill_geometry(info.get('geometry_estimate', {}),
                                          allow_prefill=not self.checkpoint_path.text().strip(),
                                          replace_manual=replace_manual)
        self.redraw_timer.start()  # Predicted motion arrows appear once preprocessing is ready.

    def _update_run_device(self, payload):
        backend = payload.get('backend')
        if backend:
            report = payload.get('device_report') or {}
            reason = report.get('reason', '')
            text = (f'Input preparation · {backend.upper()}' if self.inspecting and self.run_stage is None
                    else f'Run requested {self.config.device.upper()} · using {backend.upper()}')
            if reason and reason not in ('ok', 'explicit_cpu'):
                text += ' · ' + reason
            if backend == 'cpu' and report.get('frame_workers') is not None:
                text += f" · {report['frame_workers']} frame workers"
            self.run_device.setText(text)
        if 'warnings' in payload:
            self.warnings.setText('; '.join(payload['warnings']))

    def _accept_result(self, payload):
        result = result_from_payload(payload)
        if 'preprocessing_cache' in result.provenance:
            self._set_preprocessing(result.provenance['preprocessing_cache'])
        estimate = (None if 'preprocessing_cache' in result.provenance else
                    result.provenance.get('preprocessing', {}).get('geometry_estimate'))
        if estimate is not None:
            self.controls.prefill_geometry(estimate, allow_prefill=not self.checkpoint_path.text().strip())
        self._update_run_device({'backend': result.backend, 'warnings': result.warnings,
                                 'device_report': result.provenance.get('device_report')})
        if result.n_used < 1 or result.spatial_stride != 1 or not np.any(result.validity):
            return
        # Received arrays are independent of the process accumulator. Export retains
        # this particular object even as a later snapshot replaces the displayed one.
        for arr in (result.image, result.coverage, result.validity, *result.layer_coverage.values()):
            arr.flags.writeable = False
        self.last_result = result
        self.stack_received = True
        self.preview = display_result_preview(result)
        if self.auto_levels:
            self.auto_levels = False
            self.view.blockSignals(True)
            self.view.setCurrentText('Result')
            self.view.blockSignals(False)
            self._fit_levels(draw=False)
        source = result.provenance.get('source', {}).get('path', 'unknown source')
        epoch = result.reference_epoch if result.reference_epoch is not None else 'not specified'
        quality = stack_quality_text(result)
        quality = f'\nStack quality: {quality}' if quality else ''
        self.result_label.setText(f"{'Intermediate' if result.incomplete else 'Final'} {result.stage} · "
            f"{result.image.shape[1]}×{result.image.shape[0]} · {result.n_used} used / {result.n_rejected} rejected · "
            f"{result.units} · epoch {epoch} · {result.backend}/{result.precision}{quality}\nResult source: {source}")
        self.details.setPlainText(json.dumps(result.metadata(), indent=2))
        recovered = [f'Recovered from a GPU fault by restarting processing ({self.gpu_retry})'] if self.gpu_retry else []
        self.warnings.setText('; '.join(recovered + result.warnings[:2]) +
                              (' (more in metadata)' if len(result.warnings) > 2 else ''))
        self._draw()
        self._buttons()

    def _poll(self):
        try:
            self._poll_events()
        except Exception as exc:
            # poll() may already have consumed a terminal event after this
            # preview. Never strand that finished worker if displaying it fails.
            self.error.setText(f'Could not display processing update: {exc}')
            self.status.setText('Processing stopped. Reload the capture or retry Preprocess.')
            self._finish_job(continue_run=True)
            if self.run_stage is not None:
                self._advance_run('error')

    def _poll_events(self):
        if self.job is None:
            return
        handle = self.job
        if self.cancel_started is not None:
            elapsed = time.monotonic() - self.cancel_started
            if elapsed > 3 and handle.process.is_alive():
                handle.process.kill()
            elif elapsed > 2 and handle.process.is_alive():
                handle.process.terminate()
        for event in handle.poll():
            if event.kind == 'source':
                self._input_received = True
                self._set_input(event.payload)
            elif event.kind == 'preprocessing_cache':
                self._set_preprocessing(event.payload)
            elif event.kind == 'snapshot':
                self._accept_result(event.payload)
                handle.snapshot_request.set()
            elif event.kind == 'progress' and self.cancel_started is None:
                self._update_run_device(event.payload)
                frac = event.payload.get('fraction')
                self.progress.setRange(0, 0 if frac is None else 100)
                if frac is not None:
                    self.progress.setValue(min(99, max(0, round(100*frac))))
                elapsed = time.monotonic() - self.started
                eta = f' · ~{elapsed*(1-frac)/frac:.0f}s remaining' if frac and 0 < frac < 1 else ''
                self.status.setText(f"{event.payload.get('stage', '')} · {event.payload.get('backend', '')} "
                    f"· {event.payload.get('n_used', 0)} used · {elapsed:.1f}s elapsed{eta}")
            elif event.kind in ('completed', 'cancelled', 'error'):
                self._complete_event(event)
                break

    def _complete_event(self, event):
        kind = event.kind
        retry = False
        try:
            if kind == 'completed':
                self.cache_validation = event.payload.get('cache_validation')
                if 'source_metadata' in event.payload:
                    if not self._input_received:
                        self._set_input(event.payload)
                    elif 'preprocessing_cache' in event.payload:
                        self._set_preprocessing(event.payload['preprocessing_cache'],
                                                replace_manual=self._fresh_preprocessing(event.payload))
                    ready = self.preprocessing_info.get('status') == 'ready'
                    self.status.setText(('Input preview and cached frame quality loaded. Choose settings, then Stack.'
                                         if self.preprocessing_info.get('verified') is False else
                                         'Input preview and frame quality ready. Choose settings, then Stack.') if ready
                                        else 'Input preview loaded. Preprocess to refresh frame quality, or Stack to process.')
                elif 'preprocessing_cache' in event.payload:
                    self._set_preprocessing(event.payload['preprocessing_cache'],
                        replace_manual=self._fresh_preprocessing(event.payload))
                    self.status.setText('Frame quality ready. Choose settings, then Stack.')
                else:
                    self._accept_result(event.payload)
                    self.status.setText('Processing complete.')
                self.progress.setRange(0, 100)
                self.progress.setValue(100)
            elif kind == 'error' and self._retry_after_gpu_fault(event.payload.get('message', '')):
                retry = True
            elif kind == 'error':
                self.error.setText('Processing failed: ' + event.payload.get('message', 'unknown error'))
                self.status.setText('Last received result remains inspectable.')
            else:
                self.status.setText('Processing cancelled. Last received result remains available.')
        except Exception as exc:
            # The worker has finished even if updating a widget fails. Release
            # its handle and surface the error instead of leaving Cancel enabled.
            kind = 'error'
            self.error.setText(f'Could not display processing result: {exc}')
            self.status.setText('Processing stopped. Reload the capture or retry Preprocess.')
        finally:
            self._finish_job(continue_run=True)
        if retry:
            QTimer.singleShot(0, lambda: self._start(*self.last_start))
        elif self.run_stage is not None:
            self._advance_run(kind)

    def _retry_after_gpu_fault(self, message):
        """Restart the failed job once in a new worker after a CUDA fault.

        A launch timeout (the display watchdog stopping a stalled GPU) or another
        CUDA error poisons that worker's device context; a new process gets a
        fresh one. Memory exhaustion is not retried.
        """
        if 'CUDA error' not in message or self.gpu_retry is not None or self.last_start is None or self.closing:
            return False
        self.gpu_retry = message.splitlines()[0]
        self.status.setText(f'GPU fault ({self.gpu_retry}); restarting processing in a new worker.')
        return True

    def _finish_job(self, *, continue_run=False):
        if not continue_run:
            self.run_stage = None
            self._drop_stack_output()
        self.timer.stop()
        if self.job is not None:
            self.job.close()
            self.job = None
        if self.progress.maximum() == 0:
            self.progress.setRange(0, 100)
            self.progress.setValue(0)
        self.cancel_started = None
        self._buttons()

    def _view_data(self):
        mode = self.view.currentText()
        if mode == 'Input':
            return self.input_image, None
        if self.preview is None:
            return None, None
        if mode == 'Result':
            return self.preview.image, self.preview.validity
        if mode == 'Validity':
            return self.preview.validity, None
        if mode == 'Coverage':
            return self.preview.coverage, None
        return self.preview.layer_coverage.get('globe' if mode == 'Globe coverage' else 'ring'), None

    def _fit_levels(self, *, draw=True):
        arr, mask = self._view_data()
        if arr is None:
            return
        valid = np.isfinite(arr)
        if mask is not None:
            valid &= mask
        values = np.asarray(arr)[valid]
        # The preview may omit the brightest pixel. Fit white against the full
        # scientific view, retaining common levels across RGB channels.
        mode = self.view.currentText()
        if mode in ('Coverage', 'Globe coverage', 'Ring coverage', 'Validity'):
            # Zero means no support. Uniform positive coverage stays visible.
            low = 0.
        else:
            low = float(np.percentile(values, 1)) if values.size else 0.
        source = self.input_metadata if mode == 'Input' else {}
        gain = 1.
        maximum = float(values.max()) if values.size else 0.
        if mode == 'Input':
            if self.input_max is not None:maximum = max(maximum, self.input_max)
        elif self.last_result is not None:
            result = self.last_result
            full_mask = None
            if mode == 'Result':
                full, full_mask = result.image, result.validity
                source = result.provenance.get('source', {})
                if result.units == 'e-':
                    gain = result.provenance.get('config', {}).get('gain_e_per_adu') or 1.
            elif mode == 'Coverage':full = result.coverage
            elif mode == 'Validity':full = result.validity
            else:full = result.layer_coverage.get('globe' if mode == 'Globe coverage' else 'ring')
            if full is not None:
                supported = np.isfinite(full)
                if full_mask is not None:supported &= full_mask
                maximum = max(maximum, float(np.max(full, where=supported, initial=0)))
        # Floating radiance/coverage has no nominal detector ceiling. Validity
        # is bounded by one; raw ADU and gain-scaled ADU use the capture range.
        full_scale = 1. if mode == 'Validity' else float('inf')
        bits = source.get('bit_depth')
        if source.get('units') == 'adu' and isinstance(bits, int) and 0 < bits <= 32:
            full_scale = ((1 << bits)-1) * gain
        high = min(1.43 * maximum, full_scale) if maximum > 0 else min(1., full_scale)
        if mode == 'Result' and self.last_result is not None:
            normalisation = self.last_result.provenance.get('brightness_normalisation', {})
            if normalisation.get('applied'):
                # Preserve the requested percentage in preview/default export;
                # automatic display stretching must not undo output normalisation.
                low, high = 0., normalisation['full_scale']
        if high <= low:
            low = high - 1.
        self.black.blockSignals(True)
        self.white.blockSignals(True)
        self.black.setValue(float(low))
        self.white.setValue(float(high))
        self.black.blockSignals(False)
        self.white.blockSignals(False)
        if draw:
            self._draw()

    def _draw(self, *_args):
        if not hasattr(self, 'histogram'):
            return
        mode = self.view.currentText()
        arr, mask = self._view_data()
        if arr is None:
            self.image_label.setText('This view is not available for the current source/result.')
            return
        ch_idx = self.channel.currentIndex() if arr.ndim == 3 else 0
        lo, hi = self.black.value(), self.white.value()
        base_key = (mode, id(arr), id(mask), ch_idx, lo, hi)
        if self._base_cache is None or self._base_cache[0] != base_key:
            view_arr = arr[..., ch_idx - 1] if ch_idx else arr
            view_mask = mask[..., ch_idx - 1] if ch_idx and mask is not None and mask.ndim == 3 else mask
            q = _to_qimage(view_arr, lo, hi, view_mask)
            if view_arr.dtype.kind in 'ui' and view_mask is None:
                valid_mean = 1.0
                samples = view_arr
            else:
                valid = np.ones(view_arr.shape, dtype=bool) if view_arr.dtype.kind in 'ui' else np.isfinite(view_arr)
                if view_mask is not None:
                    valid &= view_mask
                valid_mean = float(valid.mean())
                samples = view_arr[valid]
            hist_samples = samples.view(np.uint8) if samples.dtype == np.bool_ else samples
            clipped = int(np.count_nonzero((hist_samples < lo) | (hist_samples > hi)))
            bins = np.histogram(hist_samples, bins=16, range=(lo, hi if hi > lo else lo + 1))[0] if hist_samples.size else np.zeros(16)
            heights = np.rint(bins / max(1, bins.max()) * 7).astype(int)
            bars = ''.join('▁▂▃▄▅▆▇█'[n] for n in heights)
            hist_line = (f'Preview histogram {bars} · valid {valid_mean:.1%} · '
                         f'{clipped} display-clipped samples · magenta = missing support.\n'
                         'Coverage shows accumulation weights, not calibrated uncertainty. Zoom refers to preview pixels.')
            self._base_cache = (base_key, q, hist_line, arr, mask)
            self._scaled_cache = None
        _, q, hist_line, _, _ = self._base_cache
        zoom_text = self.zoom.currentText()
        if zoom_text == 'Fit':
            size = self.canvas.viewport().size()
            scale_key = (base_key, 'Fit', size.width(), size.height())
        else:
            scale = float(zoom_text.rstrip('%')) / 100
            scale_key = (base_key, max(1, int(q.width() * scale)), max(1, int(q.height() * scale)))
        if self._scaled_cache is None or self._scaled_cache[0] != scale_key:
            scaled = QPixmap.fromImage(q)
            if zoom_text == 'Fit':
                scaled = scaled.scaled(size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.FastTransformation)
            else:
                scaled = scaled.scaled(scale_key[1], scale_key[2])
            self._scaled_cache = (scale_key, scaled)
        base_pixmap = self._scaled_cache[1]
        # Paint all active overlays onto a copy of the cached scaled pixmap with a single QPainter.
        pixmap = base_pixmap.copy()
        painter = None

        def get_painter():
            nonlocal painter
            if painter is None:
                painter = QPainter(pixmap)
                painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            return painter

        notes = [
            self._paint_motion(get_painter, pixmap, arr.shape),
            self._paint_moons(get_painter, pixmap, arr),
            self._paint_region(get_painter, pixmap, arr.shape),
        ]
        if painter is not None:
            painter.end()
        motion = ' '.join(filter(None, notes))
        self.image_label.setPixmap(pixmap)
        self.image_label.resize(pixmap.size())
        sampling = ('Nearest-neighbour Bayer display; scientific masks are unchanged.\n'
                    if mode != 'Input' and self.preview is not None
                    and 'display_sampling' in self.preview.provenance else '')
        self.histogram.setText(sampling + hist_line + (f'\n{motion}' if motion else ''))

    def _paint_motion(self, get_painter, pixmap, shape):
        """Draw the predicted motion arrows on ``pixmap`` after preprocessing; returns a note."""
        if not self.motion_check.isChecked() or self.preprocessing_info.get('status') != 'ready':
            return ''
        from planetrecon.gui.motion import predicted_motion
        try:
            config = self.controls.configuration()
            stride = (self.input_stride if self.view.currentText() == 'Input' else
                      self.preview.spatial_stride if self.preview is not None else 1)
            # Geometry is in the stacking region's pixels; the Input view shows the whole detector.
            ox, oy, extent = 0, 0, (shape[0] * stride, shape[1] * stride)
            if self.view.currentText() == 'Input' and self.applied_region is not None:
                ox, oy, w, h = self.applied_region
                extent = (h, w)
            grid = None
            drizzle = (self.preview.provenance.get('drizzle')
                       if self.view.currentText() != 'Input' and self.preview is not None else None)
            if drizzle:
                from planetrecon.pipeline.drizzle import OutputGrid
                grid = OutputGrid(drizzle['capture_shape'], drizzle['scale'])
                extent = grid.native
            motion_key = (
                extent, config.geometry_mode, config.field_center_x, config.field_center_y,
                config.equatorial_radius_px, config.flattening, config.pole_pa_rad,
                config.sub_obs_lat_rad, config.sub_obs_lon0_rad, config.surface_rate_rad_s,
                config.field_rate_rad_s, config.field_angle0_rad, config.reference_epoch_s,
                config.rotation_planet, config.reverse_rotation, config.ring_outer_radius_px,
            )
            if self._motion_cache is None or self._motion_cache[0] != motion_key:
                self._motion_cache = (motion_key, predicted_motion(config, extent))
            arrows, notes = self._motion_cache[1]
        except ValueError as exc:
            return f'Predicted motion unavailable: {exc}'
        colours = {'surface': (QColor(255, 176, 0), 'amber'), 'field': (QColor(0, 220, 255), 'cyan'),
                   'north': (QColor(110, 240, 110), 'green')}
        if arrows:
            sx, sy = pixmap.width() / shape[1], pixmap.height() / shape[0]

            def point(x, y):
                # Detector pixel centres onto the strided preview, then the pixmap.
                if grid is not None:
                    x, y = grid.edges(x, 1), grid.edges(y, 0)
                return QPointF(((x + ox - .5) / stride + .5) * sx, ((y + oy - .5) / stride + .5) * sy)
            painter = get_painter()
            head = max(8., .03 * min(pixmap.width(), pixmap.height()))
            for arrow in arrows:
                _draw_arrow(painter, [point(x, y) for x, y in arrow.points], colours[arrow.kind][0], head, arrow.label,
                            label_at_head=arrow.kind == 'north')
        described = ', '.join(f'{a.label} ({colours[a.kind][1]})' for a in arrows if a.kind != 'north')
        north = ('North (green N) follows the pole position angle; Flip pole if it points the wrong way.'
                 if any(a.kind == 'north' for a in arrows) else '')
        return ' '.join(filter(None, [f'Predicted motion: {described}; check against the capture.'
                                      if described else '', north, *notes]))

    # Stacking region -------------------------------------------------------------------------------

    def _place_region(self):
        """Place the region on this capture's frame, whose size it is centred on or offset within."""
        self.region_placed = False
        frame = None
        if self.path is not None and self.controls.fields['region'].text().strip():
            from planetrecon.io.source import open_source
            self.controls.region_frame = None  # The last capture's frame must not refuse this one's.
            cfg = self.controls.configuration()
            with open_source(self.path, endian_convention=cfg.endian_convention,
                             endian_override=cfg.endian_override, bayer_override=cfg.bayer_override,
                             recover_complete_frames=cfg.recover_complete_frames) as source:
                height, width = source.frame_shape()[:2]
            frame = int(width), int(height)
        self.applied_region = self.controls.place_region(frame)
        self.region_placed = True
        self._region_buttons()

    def _detector_size(self):
        """(width, height) of the whole detector the Input view shows, or None before a capture loads."""
        meta = self.input_metadata or {}
        whole = meta.get('extras', {}).get('stack_region', {}).get('value')
        if whole:
            return int(whole['detector_width']), int(whole['detector_height'])
        if 'width' in meta and 'height' in meta:
            return int(meta['width']), int(meta['height'])
        return None

    def _set_region(self, region):
        self.controls.set_region(region, self._detector_size() or ())
        self._region_changed()

    def _recentre_region(self):
        if self._region_busy():
            return
        self.controls.region_place = None
        self._region_changed()
        self._save_settings()  # The size, whose edits save the settings, is unchanged.

    def _region_buttons(self):
        """A region that was never placed is already centred."""
        self.recentre_btn.setEnabled(self.controls.region_place is not None and not self._region_busy())

    def _region_changed(self):
        """Apply the region in the control: entered positions follow its origin, and the capture's
        preprocessing for that region (its own cache) is loaded."""
        old, placed = self.applied_region, self.region_placed
        try:
            self._place_region()
        except (OSError, ValueError, TypeError) as exc:
            self.error.setText(str(exc))
            return
        region = self.applied_region
        if region == old and placed:
            self._draw()
            return
        self.error.clear()
        # Automatic geometry belongs to the old region's preprocessing; entered positions move
        # with the origin (region pixels are detector pixels less the origin).
        self.controls.clear_geometry_estimate()
        (ox, oy), (nx, ny) = (old[:2] if old else (0, 0)), (region[:2] if region else (0, 0))
        self.controls.shift_positions(ox - nx, oy - ny)
        self._save_settings()
        if self.path is not None and self.job is None and self.run_stage is None and not self.batch_active:
            self._capture_ready()
        self._draw()

    def _region_busy(self):
        return self.job is not None or self.run_stage is not None or self.batch_active or self.closing

    def _region_screen(self):
        """(scale x, scale y) from detector pixels to the displayed Input pixmap, or None."""
        pixmap = self.image_label.pixmap()
        if (self.view.currentText() != 'Input' or self.input_image is None or pixmap is None
                or pixmap.isNull() or self._detector_size() is None):
            return None
        shape = np.shape(self.input_image)
        stride = max(1, self.input_stride)
        return pixmap.width() / (shape[1] * stride), pixmap.height() / (shape[0] * stride)

    def _paint_region(self, get_painter, pixmap, shape):
        if self.view.currentText() != 'Input' or self.input_image is None:
            return ''
        region, frame = self.region_drag or self.applied_region, self._detector_size()
        if region is None or frame is None:
            return 'Drag a box on the Input view to stack part of the frame.'
        stride = max(1, self.input_stride)
        sx, sy = pixmap.width() / (shape[1] * stride), pixmap.height() / (shape[0] * stride)
        x, y, w, h = region
        box = QRectF(x * sx, y * sy, w * sx, h * sy)
        painter = get_painter()
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        shade = QColor(0, 0, 0, 120)
        full = QRectF(0, 0, pixmap.width(), pixmap.height())
        for part in (QRectF(0, 0, full.width(), box.top()), QRectF(0, box.bottom(), full.width(), full.height() - box.bottom()),
                     QRectF(0, box.top(), box.left(), box.height()),
                     QRectF(box.right(), box.top(), full.width() - box.right(), box.height())):
            if part.width() > 0 and part.height() > 0:
                painter.fillRect(part, shade)
        pen = QPen(QColor(255, 220, 0), 1.5, Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(box)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 220, 0))
        for cx in (box.left(), box.right()):
            for cy in (box.top(), box.bottom()):
                painter.drawRect(QRectF(cx - 3, cy - 3, 6, 6))
        painter.restore()
        from planetrecon.io.region import offset_text
        return f'Stacking region {w}×{h}, offset ({offset_text(region, frame)}) from the centre.'

    REGION_GRAB_PX = 7  # Screen pixels within which an edge or corner is grabbed.

    def _region_hit(self, pos, scale):
        """What a press at ``pos`` grabs: ('move', None), ('edges', set of l/r/t/b) or ('new', None)."""
        region = self.applied_region
        if region is None:
            return 'new', None
        sx, sy = scale
        x, y, w, h = region
        left, right, top, bottom = x * sx, (x + w) * sx, y * sy, (y + h) * sy
        grab = self.REGION_GRAB_PX
        inside_x = left - grab <= pos.x() <= right + grab
        inside_y = top - grab <= pos.y() <= bottom + grab
        edges = set()
        if inside_y and abs(pos.x() - left) <= grab:
            edges.add('l')
        elif inside_y and abs(pos.x() - right) <= grab:
            edges.add('r')
        if inside_x and abs(pos.y() - top) <= grab:
            edges.add('t')
        elif inside_x and abs(pos.y() - bottom) <= grab:
            edges.add('b')
        if edges:
            return 'edges', edges
        if left < pos.x() < right and top < pos.y() < bottom:
            return 'move', None
        return 'new', None

    def _region_mouse(self, event):
        """Press, drag and release on the Input view draw, move or resize the stacking region."""
        kind = event.type()
        if kind not in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseMove, QEvent.Type.MouseButtonRelease):
            return False
        scale = self._region_screen()
        if scale is None:
            return False
        pos = event.position()
        width, height = self._detector_size()
        sx, sy = scale
        point = (min(max(pos.x() / sx, 0.), width), min(max(pos.y() / sy, 0.), height))
        if kind == QEvent.Type.MouseButtonPress:
            if event.button() != Qt.MouseButton.LeftButton or self._region_busy():
                return False
            mode, edges = self._region_hit(pos, scale)
            self.region_grab = (mode, edges, point, self.applied_region)
            return True
        grab = self.region_grab
        if kind == QEvent.Type.MouseMove and grab is None:
            mode, edges = self._region_hit(pos, scale)
            cursor = (Qt.CursorShape.SizeAllCursor if mode == 'move' else
                      Qt.CursorShape.CrossCursor if mode == 'new' else
                      Qt.CursorShape.SizeFDiagCursor if edges in ({'l', 't'}, {'r', 'b'}) else
                      Qt.CursorShape.SizeBDiagCursor if len(edges) == 2 else
                      Qt.CursorShape.SizeHorCursor if edges & {'l', 'r'} else Qt.CursorShape.SizeVerCursor)
            self.image_label.setCursor(cursor)
            return False
        if grab is None:
            return False
        mode, edges, start, original = grab
        if mode == 'new':
            x0, x1 = sorted((start[0], point[0]))
            y0, y1 = sorted((start[1], point[1]))
        elif mode == 'move':
            x, y, w, h = original
            dx = min(max(point[0] - start[0], -x), width - x - w)
            dy = min(max(point[1] - start[1], -y), height - y - h)
            x0, y0, x1, y1 = x + dx, y + dy, x + w + dx, y + h + dy
        else:
            x, y, w, h = original
            x0, y0, x1, y1 = x, y, x + w, y + h
            if 'l' in edges:
                x0 = point[0]
            if 'r' in edges:
                x1 = point[0]
            if 't' in edges:
                y0 = point[1]
            if 'b' in edges:
                y1 = point[1]
            x0, x1 = sorted((x0, x1))
            y0, y1 = sorted((y0, y1))
        region = _snap_region(x0, y0, x1, y1, width, height)
        if kind == QEvent.Type.MouseMove:
            if region != self.region_drag:
                self.region_drag = region
                self._draw()
            return True
        self.region_grab = None
        self.region_drag = None
        if mode == 'new' and (region is None or max(x1 - x0, y1 - y0) < 4 / min(sx, sy)):
            self._draw()  # A click, not a drag: keep the region.
            return True
        if region is not None:
            self._set_region(region)
        return True

    def _paint_moons(self, get_painter, pixmap, arr):
        """Point to the moons the displayed stack found and stacked separately; returns a note."""
        if (not self.moons_check.isChecked() or self.view.currentText() == 'Input'
                or self.preview is None):
            return ''
        from planetrecon.gui.moon_markers import moon_markers
        stride = self.preview.spatial_stride
        if self._moon_markers_cache is None or self._moon_markers_cache[0] is not self.preview:
            self._moon_markers_cache = (self.preview, moon_markers(self.preview.provenance, self.preview.image, stride))
        markers, notes = self._moon_markers_cache[1]
        if markers:
            shape = arr.shape
            sx, sy = pixmap.width() / shape[1], pixmap.height() / shape[0]

            def point(x, y):
                return QPointF(((x - .5) / stride + .5) * sx, ((y - .5) / stride + .5) * sy)
            painter = get_painter()
            head = max(7., .022 * min(pixmap.width(), pixmap.height()))
            for marker in markers:
                _draw_arrow(painter, [point(x, y) for x, y in marker.points], QColor(120, 255, 120), head,
                            marker.label)
        return ' '.join(notes)

    def _export_options(self):
        encoding = self.encoding.currentText()
        for edit in (self.save_black, self.save_white):
            edit.setEnabled(encoding != 'tiff32_raw')
        self.save_gamma.setEnabled(encoding in ('png16', 'tiff16'))

    def _parse_save_number(self, text, name, fallback=None):
        text = text.strip().replace('\u2212', '-')
        if not text:
            return fallback
        try:
            return float(text)
        except ValueError:
            try:
                return float(text.replace(',', '.'))
            except ValueError:
                raise ValueError(f'{name} {text!r} is not a number') from None

    def _export_levels(self):
        """The typed export black and white; None where the box is blank."""
        return (self._parse_save_number(self.save_black.text(), 'Export black'),
                self._parse_save_number(self.save_white.text(), 'Export white'))

    def _mapped_export(self, black, white):
        encoding = self.encoding.currentText()
        return ExportConfig(encoding, black, white,
            self._parse_save_number(self.save_gamma.text(), 'Display gamma') if encoding != 'tiff32' else None,
            self.save_coverage.isChecked())

    def _export_config(self):
        if self.encoding.currentText() == 'tiff32_raw':
            return ExportConfig('tiff32_raw', coverage=self.save_coverage.isChecked())
        black, white = self._export_levels()
        return self._mapped_export(self.black.value() if black is None else black,
                                   self.white.value() if white is None else white)

    def _check_ims_site(self):
        if self.save_ims.isChecked():
            from planetrecon.winjupos import parse_site
            parse_site(self.ims_site.text())

    def _save_cached_ims(self):
        if not self.cached_ims_btn.isEnabled():
            return
        from planetrecon.winjupos import cached_ims, write_ims

        def check(path):
            if path.suffix.lower() != '.ims':
                raise ValueError('use the suffix .ims')
        try:
            data, note = cached_ims(self.path, self.preprocessing_info.get('geometry_estimate', {}),
                                    self.controls.configuration(), self.ims_site.text())
            chosen = confirm_save_path(
                self.window, 'Save WinJUPOS measurements',
                Path(self._dialog_directory()) / (self.path.stem + '.ims'),
                'WinJUPOS measurements (*.ims)', '.ims', 'Replace measurements?',
                remember_directory=self._remember_directory, check=check)
            if chosen is None:
                return
            path, overwrite = chosen
            write_ims(path, data, overwrite=overwrite)
        except (ValueError, TypeError, OSError) as exc:
            self.save_status.setText(f'WinJUPOS measurements not saved: {exc}')
        else:
            self.save_status.setText(f'Saved WinJUPOS measurements: {path}' + (f' ({note})' if note else ''))

    def _check_export_settings(self):
        """Raise ValueError for typed settings no stack could be saved with. A blank level
        takes the completed stack's, not known yet, so it cannot conflict here."""
        self._check_ims_site()
        if self.encoding.currentText() != 'tiff32_raw':
            black, white = self._export_levels()
            if black is None:
                black = 0. if white is None else white - max(1., abs(white))
            self._mapped_export(black, black + max(1., abs(black)) if white is None else white)

    def _export_extension(self):
        return '.png' if self.encoding.currentText() == 'png16' else '.tif'

    def _choose_output(self, title, suggested):
        """Ask for a writable image destination, again after a refusal; (path, overwrite) or None."""
        extension, encoding = self._export_extension(), self.encoding.currentText()
        return confirm_save_path(
            self.window, title, suggested, 'PNG (*.png)' if extension == '.png' else 'TIFF (*.tif *.tiff)',
            extension, 'Replace image?', remember_directory=self._remember_directory,
            check=lambda path: check_destination(path, encoding), ask_again=True)

    def _save_stack(self, path, overwrite, named=False):
        """Save the completed stack; blank export levels are fitted to it, as for Batch."""
        self.view.setCurrentText('Result')
        self._fit_levels()
        try:
            config = self._export_config()
        except ValueError as exc:
            # One typed level can lie beyond the stack's other, fitted one. Save it regardless.
            config = self._mapped_export(self.black.value(), self.white.value())
            self.error.setText(f'Export levels: {exc}. Saved with the display levels instead.')
        if named:
            from planetrecon.gui.batch import result_output
            path = result_output(path, self.last_result.provenance)
        self.stack_saving = True
        self.stack_saving = self.save_result(path, config, overwrite=overwrite)

    def _save_elsewhere(self, path):
        """The completed stack is only in memory: ask for another destination after a failed save."""
        if self.last_result is None or self.closing:
            return
        chosen = self._choose_output('Save failed: choose where to save the stacked image', path)
        if chosen is None:
            self.save_status.setText(self.save_status.text() + '\nThe stack was not saved.')
        else:
            self._save_stack(*chosen)

    def save_result(self, path, config=ExportConfig(), *, overwrite=False):
        if self.last_result is None or self.export_worker is not None or self.closing:
            return False
        ims = (self.path, self.ims_site.text()) if self.save_ims.isChecked() and self.path else None
        self.export_worker = ExportWorker(self.last_result, Path(path), config, overwrite, ims)
        self.export_worker.outcome.connect(self._save_outcome)
        self.export_worker.finished.connect(self._save_finished)
        self.save_status.setText(f"Saving {'intermediate' if self.last_result.incomplete else 'final'} "
                                 f"{config.encoding} from {self.last_result.n_used} frames…")
        self.export_worker.start()
        self._buttons()
        return True

    def _choose_ser_export(self):
        if not self.export_ser_btn.isEnabled():
            return
        chosen = confirm_save_path(
            self.window, 'Export filtered SER',
            Path(self._dialog_directory()) / (self.path.stem + '_filtered.ser'),
            'SER capture (*.ser)', '.ser', 'Replace SER?',
            remember_directory=self._remember_directory,
        )
        if chosen is not None:
            destination, overwrite = chosen
            self.save_filtered_ser(destination, overwrite=overwrite)

    def save_filtered_ser(self, path, *, overwrite=False):
        self._ser_export_buttons()
        if not self.export_ser_btn.isEnabled():
            return False
        try:
            config = self.controls.configuration()
        except ValueError as exc:
            self.ser_export_status.setText(f'Export settings: {exc}')
            return False
        self._stop_frame_preview()
        self.export_worker = SERExportWorker(self.path, Path(path), config,
            self.preprocessing_info.get('path'), self.preprocessing_info['digest'],
            dict(self.cache_validation) if self.cache_validation else None, overwrite,
            float(self.ser_min_quality.text()) if self.ser_quality_check.isChecked() else None,
            verify_cache=self.validate_cache.isChecked())
        self.export_worker.progress.connect(self._ser_export_progress)
        self.export_worker.outcome.connect(self._save_outcome)
        self.export_worker.finished.connect(self._save_finished)
        self.ser_export_status.setText('Preparing filtered SER export…')
        self.export_worker.start()
        self._buttons()
        return True

    def _ser_export_progress(self, stage, done, total):
        self.ser_export_status.setText(f'{stage}: {done:,}/{total:,} frames')

    def _cancel_save(self):
        if self.batch_saving:
            self._stop_batch()
        if self.export_worker is not None:
            self.export_worker.cancel_event.set()
            self.save_status.setText('Cancelling save before publication…')
            if isinstance(self.export_worker, SERExportWorker):
                self.ser_export_status.setText('Cancelling SER export…')

    def _save_outcome(self, report, error):
        if isinstance(self.export_worker, SERExportWorker) or isinstance(report, SERExportReport):
            if error is not None:
                self.ser_export_status.setText('SER export cancelled.' if isinstance(error, ExportCancelled)
                                               else f'SER export failed: {error}')
            else:
                self.ser_export_status.setText(f'Saved {report.path} · {report.n_written:,}/{report.n_input:,} frames in capture order')
            return
        if self.batch_saving and self.batch_current is not None:
            self.batch_current.status = ('cancelled' if isinstance(error, ExportCancelled) else
                                         'failed' if error is not None else 'saved')
            self.batch_current.detail = str(error) if error is not None else ' · '.join(filter(None, (
                f'recovered from a GPU fault ({self.gpu_retry})' if self.gpu_retry else '',
                self.export_worker.ims_error)))
            self._batch_display()
        if error is not None:
            self.save_status.setText('Save cancelled.' if isinstance(error, ExportCancelled) else f'Save failed: {error}')
            if self.stack_saving and not isinstance(error, ExportCancelled):
                self.failed_save = self.export_worker.path
        else:
            counts = report.metadata['counts']
            self.save_status.setText(f"Saved {report.path} · {counts['clipped_pixels']} clipped pixels · "
                f"{counts['invalid_pixels']} invalid pixels · {'incomplete' if report.metadata['result']['incomplete'] else 'final'}\n"
                f"Metadata: {report.sidecar}"
                + (f'\n{self.export_worker.ims_status}' if self.export_worker.ims_status else ''))

    def _save_finished(self):
        worker = self.export_worker
        if worker is not None:
            worker.wait()
            worker.deleteLater()
            self.export_worker = None
        was_batch = self.batch_saving
        self.batch_saving = self.stack_saving = False
        failed, self.failed_save = self.failed_save, None
        self._buttons()
        if self.closing:
            self.window.close()
        elif was_batch and self.batch_active:
            self._next_batch()
        elif failed is not None:
            QTimer.singleShot(0, lambda: self._save_elsewhere(failed))

    def _shutdown(self, *_args):
        self._stop_frame_preview()
        self.settings_timer.stop()
        self._stop_batch()
        self._save_settings()
        self.run_stage = None
        self._finish_job()
        self._cancel_save()


def main(argv=None):
    return run_app(MainWindow, create_app, argv)
