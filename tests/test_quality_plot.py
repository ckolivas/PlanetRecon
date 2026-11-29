"""The plot must describe the actual next-run mask, including cache lifecycle."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
import pytest

from planetrecon.pipeline.preprocess import FrameSelection
from planetrecon.pipeline.preprocess_cache import cache_report, quality_plot_data
from test_w14 import gui, pump


def report(scores=(0, 50, 75, 100, 90, np.nan), accepted=(True, True, True, True, False, False)):
    reasons = {'low_quality': [], 'width_outlier': [4], 'height_outlier': [], 'clipped_target': [],
               'no_target': [5], 'invalid': [], 'saturated': []}
    selection = FrameSelection(np.array(accepted), np.array([[q, 1, 1, 0] for q in scores]),
        {'rejected_indices_by_reason': {k: [i for i in v if i < len(scores)] for k, v in reasons.items()}},
        digest='plot-test')
    return {**cache_report(selection), 'frame_quality': quality_plot_data(selection)}


def test_plot_tracks_threshold_masks_order_and_cache_identity(gui):
    app, win = gui
    fields = win.controls.fields
    fields['frame_selection_mode'].setCurrentIndex(0)
    fields['stack_percent'].setValue(50)
    info = report()
    win._set_preprocessing(info)
    plot = win.quality_plot
    assert win.preview_tabs.currentWidget() is plot
    assert plot.cutoff == 50
    # Equality at the quality cutoff is excluded, and a sharp shape outlier stays excluded.
    assert plot.selected.tolist() == [False, False, True, True, False, False]
    assert 'width outlier' in plot.frame_description(4)
    assert 'Rank 2/6 (top 33.33% of all frames)' in plot.frame_description(4)
    assert 'unavailable' in plot.frame_description(5)
    plot.order_control.setCurrentIndex(1)
    assert plot.order.tolist() == [3, 4, 2, 1, 0, 5]
    assert plot.quality_ranks.tolist() == [5, 4, 3, 1, 2, 6]
    fields['stack_percent'].setValue(100)
    assert plot.cutoff == 0
    assert plot.selected.tolist() == [True, True, True, True, False, False]
    compact = {key: value for key, value in info.items() if key != 'frame_quality'}
    win._set_preprocessing(compact)
    assert plot.data is info['frame_quality']
    fields['gain_e_per_adu'].setText('2')
    assert plot.selection is None
    assert not plot.quality_ranks.size
    win._set_preprocessing({**compact, 'digest': 'different-capture'})
    assert plot.selection is None
    app.processEvents()


def test_flat_scores_count_ties_and_single_frame(gui):
    app, win = gui
    fields = win.controls.fields
    fields['stack_percent'].setValue(50)
    fields['frame_selection_mode'].setCurrentIndex(0)
    win._set_preprocessing(report((7, 7, 7, 7), (True, True, True, True)))
    plot = win.quality_plot
    assert plot.selected.all() and plot.cutoff is None
    assert plot.quality_ranks.tolist() == [1, 2, 3, 4]
    assert 'Rank 2/4 (top 50.00% of all frames)' in plot.frame_description(1)
    fields['frame_selection_mode'].setCurrentIndex(1)
    assert plot.selected.tolist() == [True, True, False, False]
    assert plot.cutoff is None  # A horizontal line cannot represent tied count selection.
    win._set_preprocessing(report((7,), (True,)))
    app.processEvents()
    assert plot.selected.tolist() == [True]
    assert 'Rank 1/1 (top 100.00% of all frames)' in plot.frame_description(0)
    assert not plot.canvas.grab().isNull()
    win._set_preprocessing(report((np.nan,), (False,)))
    assert not plot.selected.any() and plot.cutoff is None
    assert 'unavailable' in plot.frame_description(0)
    assert 'Rank 1/1' in plot.frame_description(0)
    assert not plot.canvas.grab().isNull()


@pytest.mark.parametrize('absolute', [False, True])
@pytest.mark.parametrize('logarithmic', [False, True])
def test_axis_modes_preserve_selection_and_transform_cutoff(gui, absolute, logarithmic):
    app, win = gui
    plot = win.quality_plot
    plot.set_report(report((10, 20, 40, 100, 80, np.nan)), 50, 'quality_range', True)
    selected = plot.selected.copy()
    plot.absolute_control.setChecked(absolute)
    plot.log_control.setChecked(logarithmic)
    assert plot.cutoff == 55
    np.testing.assert_array_equal(plot.selected, selected)
    scores = plot.selection.measurements[:, 0]
    positions = plot.quality_position(scores)
    assert positions[3] == 1
    assert np.isnan(positions[5])
    assert np.all(np.diff(positions[:4]) > 0)
    assert (positions[0] > 0) == absolute
    fraction = .55 if absolute else .5
    expected_cutoff = (1 + np.log10(fraction * 1000)) / 4 if logarithmic else fraction
    assert plot.quality_position(plot.cutoff) == pytest.approx(expected_cutoff)
    assert plot.axis_fraction(0) == 0
    assert plot.axis_ticks()[0] == 0
    assert not plot.canvas.grab().isNull()


@pytest.mark.parametrize('score', [0., 7., 1e-20, np.nan])
def test_log_absolute_flat_or_unavailable_quality(gui, score):
    app, win = gui
    plot = win.quality_plot
    plot.absolute_control.setChecked(True)
    plot.log_control.setChecked(True)
    plot.set_report(report((score,), (np.isfinite(score),)), 50, 'quality_range', True)
    assert plot.cutoff is None
    assert np.isfinite(plot.axis_fraction(plot.axis_ticks())).all()
    if np.isfinite(score):
        assert plot.quality_position(score) == (1 if score > 0 else 0)
    assert not plot.canvas.grab().isNull()


def test_worker_preprocess_and_inspect_deliver_plot_without_export_bloat(gui, tmp_path):
    from test_preprocess_cache import capture
    app, win = gui
    win.path = capture(tmp_path)
    win._preprocess()
    pump(app, lambda: win.job is None, timeout=20)
    assert not win.error.text()
    assert win.input_image is not None
    assert win.view.currentText() == 'Input'
    assert not win.cancel_btn.isEnabled()
    plot = win.quality_plot
    assert len(plot.selected) == 34
    assert np.flatnonzero(~plot.selection.accepted).tolist() == [32, 33]
    original = plot.selection.measurements.copy()
    win.preprocessing_info = {}
    win._refresh_preprocessing()
    win._capture_ready()
    pump(app, lambda: win.job is None, timeout=20)
    np.testing.assert_array_equal(plot.selection.measurements, original)
    win._run()
    pump(app, lambda: win.job is None, timeout=20)
    assert not win.error.text()
    assert len(plot.selected) == 34
    assert 'frame_quality' not in win.last_result.provenance['preprocessing_cache']


def test_graph_clicks_load_original_frames_in_both_orders(gui, tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from planetrecon.io.ser import write_ser
    app, win = gui
    frames = np.arange(6*12*16, dtype='u2').reshape(6, 12, 16) + 100
    win.path = write_ser(tmp_path/'frames.ser', frames)
    win._start(inspect_only=True)
    pump(app, lambda: win.job is None)
    plot = win.quality_plot
    assert plot.preview_index == 0 and not plot.frame_image.image.isNull()
    np.testing.assert_array_equal(win.quality_frame_image, frames[0])
    original_input = win.input_image.copy()
    win._set_preprocessing(report())
    app.processEvents()
    levels = win.quality_levels

    def click(rank):
        rect = plot.canvas.plot_rect()
        point = rect.center()
        point.setX(rect.left() + rank / 5 * rect.width())
        QTest.mouseClick(plot.canvas, Qt.MouseButton.LeftButton, pos=point.toPoint())

    click(1)
    assert plot.preview_index == 1
    assert 'Frame 2 · Rank 4/6 (top 66.67% of all frames)' in plot.frame_label.text()
    np.testing.assert_array_equal(win.quality_frame_image, frames[1])
    plot.order_control.setCurrentIndex(1)
    plot.absolute_control.setChecked(True)
    plot.log_control.setChecked(True)
    click(1)  # Quality rank 2 is original frame 5, a screened shape outlier.
    assert plot.preview_index == 4
    assert 'Frame 5 · Rank 2/6 (top 33.33% of all frames)' in plot.frame_label.text()
    np.testing.assert_array_equal(win.quality_frame_image, frames[4])
    assert 'width outlier' in plot.frame_label.text()
    click(5)  # Frames without a quality measurement are still inspectable.
    assert plot.preview_index == 5
    np.testing.assert_array_equal(win.quality_frame_image, frames[5])
    assert win.quality_levels == levels
    np.testing.assert_array_equal(win.input_image, original_input)
    assert win.last_result is None and not win.cancel_btn.isEnabled()


def test_any_frame_is_browsable_without_preprocessing_and_new_capture_clears_it(gui, tmp_path, monkeypatch):
    from planetrecon.io.ser import write_ser
    from planetrecon.gui import app as module
    app, win = gui
    frames = np.arange(6*12*16, dtype='u2').reshape(6, 12, 16)
    win.path = write_ser(tmp_path/'frames.ser', frames)
    win._capture_ready()  # No preprocessing cache: the first frame still loads, directly.
    assert win.job is None
    plot = win.quality_plot
    assert win.preprocessing_info['status'] == 'missing' and plot.selection is None
    assert plot.frame_count == 6 and plot.preview_index == 0 and plot.frame_spin.isEnabled()
    np.testing.assert_array_equal(win.input_image, frames[0])
    # Browsing reads the frame in this process, without a worker or preprocessing.
    monkeypatch.setattr(module, 'start_stack_job', lambda *a, **k: pytest.fail('started a job to browse'))
    plot.frame_spin.setValue(5)
    assert plot.preview_index == 4 and plot.frame_slider.value() == 4
    np.testing.assert_array_equal(win.quality_frame_image, frames[4])
    assert 'Frame 5 of 6 · not preprocessed' in plot.frame_label.text()
    plot.frame_slider.setValue(2)
    assert plot.preview_index == 2 and plot.frame_spin.value() == 3
    np.testing.assert_array_equal(win.quality_frame_image, frames[2])
    # Graph clicks move the frame controls too.
    win._set_preprocessing(report())
    win._request_quality_frame(5)
    assert plot.frame_spin.value() == 6 and plot.frame_slider.value() == 5
    source = win.frame_source
    assert source is not None
    monkeypatch.undo()
    win.path = tmp_path/'different.ser'
    write_ser(win.path, frames[:3] + 1000)
    win._capture_ready()
    # The new capture's own first frame replaces the old preview, read without a worker.
    assert win.job is None and win.frame_source is not source
    assert win.quality_plot.frame_count == 3 and win.quality_plot.preview_index == 0
    np.testing.assert_array_equal(win.quality_frame_image, frames[0] + 1000)
    np.testing.assert_array_equal(win.input_image, frames[0] + 1000)


def test_opening_a_capture_shows_its_first_frame_not_the_previous_result(gui, tmp_path, monkeypatch):
    from planetrecon.io.ser import write_ser
    app, win = gui
    frames = np.arange(4*12*16, dtype='u2').reshape(4, 12, 16) + 7
    capture = write_ser(tmp_path/'new.ser', frames)
    win.view.setCurrentText('Result')
    monkeypatch.setattr('planetrecon.gui.app.QFileDialog.getOpenFileNames', lambda *a: ([str(capture)], ''))
    win._choose()
    assert win.job is None and win.view.currentText() == 'Input'
    np.testing.assert_array_equal(win.input_image, frames[0])
    assert win.preprocess_btn.isEnabled() and win.stack_btn.isEnabled()


@pytest.mark.parametrize('color', ['mono', 'BGR', 'RGGB'])
def test_preview_reads_only_requested_frame_with_correct_colour(color):
    from planetrecon.jobs import input_frame_preview
    from planetrecon.detector import nearest_debayer_preview
    frames = np.arange(3*12*16, dtype='u2').reshape(3, 12, 16)
    if color == 'BGR':
        frames = np.stack((frames, frames+100, frames+200), axis=-1)
    reads = []
    class Source:
        def n_frames(self): return 3
        def color_mode(self): return color
        def read_raw(self, index):
            reads.append(index)
            return frames[index]
    payload = input_frame_preview(Source(), 2)
    expected = (frames[2, ..., ::-1] if color == 'BGR' else
                nearest_debayer_preview(frames[2], color) if color == 'RGGB' else frames[2])
    np.testing.assert_array_equal(payload['input_image'], expected)
    assert reads == [2] and payload['input_frame_index'] == 2
    with pytest.raises(ValueError, match='outside'):
        input_frame_preview(Source(), 3)
    assert reads == [2]


def test_disc_brightness_overlay_draws_and_describes_frames(gui):
    app, win = gui
    plot = win.quality_plot
    info = report()
    win._set_preprocessing(info)
    assert not plot.brightness_control.isEnabled()  # A four-column cache has no brightness.
    scores = (0, 50, 75, 100, 90, np.nan)
    rows = [[q, 1, 1, 0, 10 + 100 * b, 10, .1, 1] for q, b in zip(scores, (1, .6, 1, 1.1, .9, np.nan))]
    selection = FrameSelection(np.array([True, True, True, True, False, False]), np.array(rows),
        {'rejected_indices_by_reason': {'low_quality': [], 'width_outlier': [4], 'height_outlier': [],
         'clipped_target': [], 'no_target': [5], 'invalid': [], 'saturated': []}}, digest='brightness-test')
    win._set_preprocessing({**cache_report(selection), 'frame_quality': quality_plot_data(selection)})
    assert plot.brightness_control.isEnabled()
    assert 'Disc brightness 60% of median' in plot.frame_description(1)
    plot.brightness_control.setChecked(True)
    plot.canvas.resize(400, 200)
    assert not plot.canvas.grab().isNull()


def test_toggling_transparency_compensation_reloads_the_cached_scores(gui, tmp_path, monkeypatch):
    app, win = gui
    calls = []
    monkeypatch.setattr(win, '_capture_ready', lambda: calls.append('reload'))
    win.path = None
    win.controls.fields['transparency_compensation'].setChecked(True)
    assert calls == []
    win.path = tmp_path / 'capture.ser'
    win.controls.fields['transparency_compensation'].setChecked(False)
    assert calls == ['reload']


def test_a_few_screened_frames_per_column_do_not_paint_over_the_accepted_range(gui):
    """With thousands of frames per display column, the class holding most of a column's
    frames is drawn on top: 10% screened frames spread over the range stay a minority."""
    from PySide6.QtGui import QColor
    app, win = gui
    rng = np.random.default_rng(7)
    n = 200000
    scores = rng.uniform(20, 80, n)
    accepted = rng.uniform(size=n) > .1
    rejected = np.flatnonzero(~accepted).tolist()
    selection = FrameSelection(accepted, np.column_stack([scores, np.ones((n, 3))]),
        {'rejected_indices_by_reason': {'low_quality': [], 'width_outlier': rejected, 'height_outlier': [],
                                        'clipped_target': [], 'no_target': [], 'invalid': [], 'saturated': []}},
        digest='dense-plot')
    win.controls.fields['stack_percent'].setValue(100)
    win._set_preprocessing({**cache_report(selection), 'frame_quality': quality_plot_data(selection)})
    plot = win.quality_plot
    plot.canvas.resize(800, 300)
    image = plot.canvas.grab().toImage()
    green, red = QColor('#49c590').rgb(), QColor('#f07178').rgb()
    pixels = [image.pixel(x, y) for x in range(60, 780, 3) for y in range(40, 240, 3)]
    assert pixels.count(green) > 5 * pixels.count(red)
