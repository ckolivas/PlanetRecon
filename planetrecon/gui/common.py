"""Shared Qt6 helpers for the reconstruction and SER desktop windows."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QLineEdit, QMessageBox, QSpinBox,
)

from planetrecon.runtime import apply_thread_limits

# Input interpretation and calibration fields whose changes invalidate cached preprocessing.
PREPROCESSING_KEYS = (
    'bayer_override', 'endian_override', 'endian_convention', 'recover_complete_frames',
    'reject_saturated', 'bias_path', 'dark_path', 'flat_path', 'gain_e_per_adu',
    'read_noise_e', 'saturate_adu',
)


def widget_change_signal(widget):
    """Primary change signal for standard settings widgets."""
    if isinstance(widget, QComboBox):
        return widget.currentIndexChanged
    if isinstance(widget, QCheckBox):
        return widget.toggled
    if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
        return widget.valueChanged
    return widget.textChanged


def read_widget_state(fields):
    """Serialisable dict of current widget values for ``fields``."""
    state = {}
    for key, edit in fields.items():
        if isinstance(edit, QComboBox):
            state[key] = edit.currentData()
        elif isinstance(edit, QCheckBox):
            state[key] = edit.isChecked()
        elif isinstance(edit, (QSpinBox, QDoubleSpinBox)):
            edit.interpretText()
            state[key] = edit.value()
        else:
            state[key] = edit.text()
    return state


def restore_widget_state(fields, state, *, skip=()):
    """Restore ``fields`` from ``state`` with signals blocked."""
    for key, value in state.items():
        if key in skip:
            continue
        edit = fields.get(key)
        if edit is None:
            continue
        edit.blockSignals(True)
        try:
            if isinstance(edit, QComboBox):
                index = edit.findData(value)
                if index >= 0:
                    edit.setCurrentIndex(index)
            elif isinstance(edit, QCheckBox) and isinstance(value, bool):
                edit.setChecked(value)
            elif isinstance(edit, QSpinBox) and type(value) is int:
                edit.setValue(value)
            elif isinstance(edit, QDoubleSpinBox) and type(value) in (int, float):
                edit.setValue(value)
            elif isinstance(edit, QLineEdit) and isinstance(value, str):
                edit.setText(value)
        finally:
            edit.blockSignals(False)


def dialog_directory(last_directory, path):
    """Preferred starting directory for file dialogs."""
    if last_directory and Path(last_directory).is_dir():
        return last_directory
    if path is not None and path.absolute().parent.is_dir():
        return str(path.absolute().parent)
    return str(Path.cwd())


def confirm_save_path(parent, title, suggested, file_filter, default_suffix, replace_title,
                      *, remember_directory=None, check=None, ask_again=False):
    """Prompt for a save destination, apply default suffix, and confirm overwrite.

    ``check(path)`` raises ValueError or OSError for an unusable destination, which is
    reported and asked for again. With ``ask_again``, so is one whose replacement is declined.
    Returns ``(Path, overwrite)`` or ``None`` if cancelled.
    """
    while True:
        chosen, _ = QFileDialog.getSaveFileName(
            parent, title, str(suggested), file_filter,
            options=QFileDialog.Option.DontConfirmOverwrite,
        )
        if not chosen:
            return None
        dest = Path(chosen)
        if not dest.suffix:
            dest = dest.with_suffix(default_suffix)
        if check is not None:
            try:
                check(dest)
            except (ValueError, OSError) as exc:
                QMessageBox.warning(parent, title, f'Cannot save there: {exc}')
                continue
        if remember_directory is not None:
            remember_directory(dest.parent)
        if not (dest.exists() or dest.is_symlink()):
            return dest, False
        if QMessageBox.question(
            parent, replace_title, f'Replace {dest}?',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        ) == QMessageBox.StandardButton.Yes:
            return dest, True
        if not ask_again:
            return None
        suggested = dest


def compute_display_levels(image, meta, input_max=None):
    """Linear display (black, white) levels for a capture frame preview."""
    arr = np.asarray(image)
    samples = arr if arr.dtype.kind in 'ui' else arr[np.isfinite(arr)]
    black = float(np.percentile(samples, 1)) if samples.size else 0.
    maximum = input_max if input_max is not None else (float(samples.max()) if samples.size else 1.)
    bit_depth = meta.get('bit_depth', 32)
    white = min(1.43 * maximum, (1 << bit_depth) - 1 if bit_depth <= 16 else float('inf'))
    return black, max(black + 1., white)


def run_app(window_factory, create_app_fn, argv=None):
    """Shared Qt application entrypoint with clean worker shutdown."""
    apply_thread_limits()
    args = list(sys.argv[1:] if argv is None else argv)
    app = create_app_fn(args)
    win = window_factory(Path(args[0]) if args else None)
    app.aboutToQuit.connect(win._shutdown)
    win.show()
    code = app.exec()
    # An external application quit also owns any remaining background writer/encoder thread.
    win._shutdown()
    if win.export_worker is not None:
        win.export_worker.wait()
    return code
