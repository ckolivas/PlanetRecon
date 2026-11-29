"""Capture quality and the exact preprocessing mask used by the stacker."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QHBoxLayout, QLabel, QSlider, QSpinBox, QSplitter, QToolTip,
                               QVBoxLayout, QWidget)

from planetrecon.pipeline.preprocess import FrameSelection, quality_range
from planetrecon.ser_export import export_frame_mask


class QualityPlot(QWidget):
    frameRequested = Signal(int)

    def __init__(self, parent=None, *, registration_note=True):
        super().__init__(parent)
        # Stacking can still reject selected frames during registration.
        self.registration_note = ' · Before registration rejection' if registration_note else ''
        self.data = None
        self.selection = None
        self.selected = np.zeros(0, dtype=bool)
        self.order = np.zeros(0, dtype=int)
        self.quality_order = np.zeros(0, dtype=int)
        self.quality_ranks = np.zeros(0, dtype=int)
        self.cutoff = None
        self.cutoff_label = ''
        self.enabled = True
        self.percent = 100
        self.mode = 'quality_range'
        self.preview_index = None
        self.browsing_enabled = True
        self.frame_count = 0
        self._syncing = False
        self._reasons_by_frame = {}
        self._graph_version = 0
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(2)
        row = QHBoxLayout()
        title = QLabel('Frame quality')
        title.setStyleSheet('font-weight: bold')
        row.addWidget(title)
        self.order_control = QComboBox()
        self.order_control.addItems(['Capture order', 'Quality rank'])
        self.order_control.currentIndexChanged.connect(self._set_order)
        row.addWidget(self.order_control)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        row.addWidget(self.summary, 1)
        layout.addLayout(row)
        axes = QHBoxLayout()
        self.absolute_control = QCheckBox('Absolute quality (from zero)')
        self.absolute_control.setToolTip('Show raw quality scores on an axis starting at zero instead of the capture’s worst-to-best range.')
        self.log_control = QCheckBox('Log scale')
        self.log_control.setToolTip('Logarithmic above 0.1% of the axis maximum; linear near zero so zero-quality frames remain visible.')
        self.brightness_control = QCheckBox('Disc brightness')
        self.brightness_control.setToolTip('Overlay each frame’s disc brightness above the sky, relative to the capture median '
                                           '(its own scale from zero). Dips show passing cloud or haze. Needs a preprocessing '
                                           'cache made by this version.')
        self.brightness = None
        for control in (self.absolute_control, self.log_control, self.brightness_control):
            control.toggled.connect(self._invalidate_graph)
            axes.addWidget(control)
        axes.addStretch(1)
        layout.addLayout(axes)
        graph = QWidget()
        graph_layout = QVBoxLayout(graph)
        graph_layout.setContentsMargins(0, 0, 0, 0)
        self.canvas = QualityCanvas(self)
        graph_layout.addWidget(self.canvas, 1)
        self.legend = QLabel('Green: selected · Orange: below selection · Red: screened out · Bottom strip: mask')
        self.legend.setWordWrap(True)
        graph_layout.addWidget(self.legend)
        preview = QWidget()
        preview_layout = QVBoxLayout(preview)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        # Any frame of the capture can be shown, preprocessed or not.
        browse = QHBoxLayout()
        browse.addWidget(QLabel('Frame'))
        self.frame_spin = QSpinBox()
        self.frame_spin.setRange(1, 1)
        self.frame_spin.setKeyboardTracking(False)
        self.frame_spin.setToolTip('Show this capture frame (1 is the first captured).')
        self.frame_spin.valueChanged.connect(lambda value: self._browse(value - 1))
        browse.addWidget(self.frame_spin)
        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setRange(0, 0)
        self.frame_slider.setToolTip('Drag through the capture in recorded order; the frame loads on release.')
        self.frame_slider.valueChanged.connect(self._slider_moved)
        self.frame_slider.sliderReleased.connect(lambda: self._browse(self.frame_slider.value()))
        browse.addWidget(self.frame_slider, 1)
        preview_layout.addLayout(browse)
        self.frame_label = QLabel('First frame appears when the capture is loaded.')
        self.frame_label.setWordWrap(True)
        preview_layout.addWidget(self.frame_label)
        self.frame_image = FrameImage()
        preview_layout.addWidget(self.frame_image, 1)
        self.splitter = QSplitter(Qt.Orientation.Vertical)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.addWidget(graph)
        self.splitter.addWidget(preview)
        self.splitter.setSizes([280, 230])
        layout.addWidget(self.splitter, 1)
        self.set_report({}, 100, 'quality_range', True)
        self.set_frame_count(0)

    def set_frame_count(self, count):
        """Frames of the open capture that can be browsed (0: none open)."""
        self.frame_count = max(0, int(count))
        self._syncing = True
        try:
            self.frame_spin.setRange(1, max(1, self.frame_count))
            self.frame_slider.setRange(0, max(0, self.frame_count - 1))
            self.frame_slider.setPageStep(max(1, self.frame_count // 100))
        finally:
            self._syncing = False
        self._browse_controls()

    def _browse_controls(self):
        usable = self.browsing_enabled and self.frame_count > 0
        self.frame_spin.setEnabled(usable)
        self.frame_slider.setEnabled(usable)

    def _show_index(self, index):
        """Move the frame controls to ``index`` without requesting it again."""
        if index is None or not 0 <= index < max(self.frame_count, 1):
            return
        self._syncing = True
        try:
            self.frame_spin.setValue(index + 1)
            self.frame_slider.setValue(index)
        finally:
            self._syncing = False

    def _slider_moved(self, index):
        if self._syncing:
            return
        self._syncing = True
        try:
            self.frame_spin.setValue(index + 1)
        finally:
            self._syncing = False
        if not self.frame_slider.isSliderDown():
            self._browse(index)

    def _browse(self, index):
        if self._syncing or not self.browsing_enabled or not 0 <= index < self.frame_count:
            return
        if index == self.preview_index:
            return
        self._show_index(index)
        self.frameRequested.emit(index)

    def clear_preview(self):
        self.preview_index = None
        self.frame_image.image = QImage()
        self.frame_image.update()
        self.frame_label.setText('First frame appears when the capture is loaded.')
        self.canvas.update()

    def _invalidate_graph(self, *_):
        self._graph_version += 1
        self.canvas.update()

    def set_frame_preview(self, index, image):
        self.preview_index = index
        self._show_index(index)
        self.frame_image.image = image
        self.frame_image.update()
        self._frame_caption()
        self.canvas.update()

    def set_browsing_enabled(self, enabled):
        self.browsing_enabled = enabled
        self._browse_controls()
        self.canvas.setCursor(Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor)

    def _frame_caption(self):
        if self.preview_index is not None:
            index = self.preview_index
            description = (self.frame_description(index) if self.selection is not None
                           and index < len(self.selected) else
                           f'Frame {index + 1:,}' + (f' of {self.frame_count:,}' if self.frame_count else '')
                           + ('' if self.selection is not None else ' · not preprocessed'))
            self.frame_label.setText(description.replace('\n', ' · '))

    def set_report(self, report, percent, mode, enabled, *, minimum_quality=None):
        """minimum_quality replaces the percentage with a strict absolute score cutoff."""
        data = report.get('frame_quality') if report.get('status') == 'ready' else None
        if data is not self.data:
            self.data = data
            self.selection = None
            self.quality_order = np.zeros(0, dtype=int)
            self.quality_ranks = np.zeros(0, dtype=int)
            self._reasons_by_frame = {}
            brightness = None if data is None else data.get('brightness')
            self.brightness = None if brightness is None else np.asarray(brightness, dtype=float)
            if data is not None:
                scores = np.asarray(data['scores'], dtype=float)
                accepted = np.asarray(data['accepted'], dtype=bool)
                reasons_map = data.get('reasons', {})
                by_frame = {}
                for key, indices in reasons_map.items():
                    label = key.replace('_', ' ')
                    for idx in indices:
                        by_frame.setdefault(int(idx), []).append(label)
                self._reasons_by_frame = by_frame
                self.selection = FrameSelection(accepted, scores[:, None],
                                                {'rejected_indices_by_reason': reasons_map})
                self.low, self.high = quality_range(self.selection)
                self.normalized = np.full(scores.shape, np.nan)
                finite = np.isfinite(scores)
                # Match the graph exactly: stable ties in capture order and
                # unavailable scores at the end, including screened frames.
                self.quality_order = np.argsort(-np.where(finite, scores, -np.inf), kind='stable')
                self.quality_ranks = np.empty(len(scores), dtype=int)
                self.quality_ranks[self.quality_order] = np.arange(1, len(scores) + 1)
                if self.low is not None:
                    self.normalized[finite] = (100 * (scores[finite] - self.low) / (self.high - self.low)
                                              if self.high > self.low else 100.)
                self._set_order()
        self.percent, self.mode, self.enabled = percent, mode, enabled
        self.cutoff = None
        self.cutoff_label = f'Upper {percent}% cutoff'
        if self.selection is None:
            self.selected = np.zeros(0, dtype=bool)
            self.order = np.zeros(0, dtype=int)
            self.summary.setText('Open a preprocessed capture or use Preprocess to load frame quality.')
        elif not enabled:
            self.selected = np.ones(len(self.selection.accepted), dtype=bool)
            self.summary.setText('Cached screening and quality selection disabled')
        else:
            try:
                # The same rule as the export, so the graph is the exported mask.
                self.selected = export_frame_mask(self.selection, percent, mode, minimum_quality)
                error = None
            except ValueError as exc:
                self.selected = np.zeros(len(self.selection.accepted), dtype=bool)
                error = str(exc)
            screened = int((~self.selection.accepted).sum())
            below = int((self.selection.accepted & ~self.selected).sum())
            selection_text = f'Best {percent}% by count'
            if error is not None:
                selection_text = error
            elif minimum_quality is not None:
                self.cutoff = float(minimum_quality)
                self.cutoff_label = f'Quality > {self.cutoff:.5g}'
                selection_text = f'Absolute quality above {self.cutoff:.5g}'
            elif mode == 'quality_range':
                selection_text = f'Upper {percent}% of quality range'
                if self.low is not None and self.high > self.low:
                    self.cutoff = self.low + (self.high - self.low) * (1 - percent / 100.)
                    selection_text += f' · cutoff {self.cutoff:.5g}'
                else:
                    selection_text += ' · flat/unavailable range'
            self.summary.setText(f'{selection_text} · {self.selected.sum():,}/{len(self.selected):,} selected'
                                 f' · {screened:,} screened out · {below:,} below selection')
        self.legend.setText(
            'Green: selected · Orange: below selection · Red: screened out · Bottom strip: mask' + self.registration_note
            if enabled else 'Grey: measured quality · Screening masks are inactive; run-time validity checks still apply')
        self.order_control.setEnabled(self.selection is not None)
        self.brightness_control.setEnabled(self.brightness is not None)
        self._frame_caption()
        self._invalidate_graph()

    def _set_order(self, *_):
        if self.selection is not None:
            self.order = (self.quality_order if self.order_control.currentIndex()
                          else np.arange(len(self.quality_order)))
        self._invalidate_graph()

    def axis_maximum(self):
        if self.absolute_control.isChecked() and self.selection is not None:
            return self.high if self.high is not None and self.high > 0 else 1.
        return 100.

    def axis_fraction(self, values):
        """Map displayed axis units to height, preserving zero on either scale."""
        fraction = np.asarray(values, dtype=float) / self.axis_maximum()
        if self.log_control.isChecked():
            # Three logarithmic decades above a linear toe. Work in relative
            # units to keep very small absolute quality scores well conditioned.
            relative = fraction * 1000
            fraction = np.where(relative <= 1, relative,
                                1 + np.log10(np.maximum(relative, 1))) / 4
        return fraction

    def quality_position(self, scores):
        values = np.asarray(scores, dtype=float)
        if not self.absolute_control.isChecked():
            values = ((values - self.low) / (self.high - self.low) * 100
                      if self.low is not None and self.high > self.low
                      else np.where(np.isfinite(values), 100., np.nan))
        return self.axis_fraction(values)

    def axis_ticks(self):
        fractions = (0, .001, .01, .1, 1) if self.log_control.isChecked() else (0, .25, .5, .75, 1)
        return np.asarray(fractions) * self.axis_maximum()

    def axis_title(self):
        title = ('Absolute quality' if self.absolute_control.isChecked() else
                 'Quality range (%) — worst to best' if self.low != self.high else
                 'Quality range (%) — all measured scores equal')
        return title + (' · log (linear near zero)' if self.log_control.isChecked() else '')

    def frame_description(self, index):
        score = self.selection.measurements[index, 0]
        rank, total = int(self.quality_ranks[index]), len(self.quality_ranks)
        ranking = f'Rank {rank:,}/{total:,} (top {100 * rank / total:.2f}% of all frames)'
        quality = f'{score:.6g} ({self.normalized[index]:.1f}% of range)' if np.isfinite(score) else 'unavailable'
        reasons = self._reasons_by_frame.get(int(index), ())
        if not self.enabled:
            state = 'Screening disabled'
        elif not self.selection.accepted[index]:
            state = 'Screened out'
        elif not self.selected[index]:
            state = 'Below selection'
        else:
            state = 'Selected'
        if self.brightness is not None and np.isfinite(self.brightness[index]):
            quality += f' · Disc brightness {100 * self.brightness[index]:.0f}% of median'
        return f'Frame {index + 1:,} · {ranking} · Quality {quality}\n{state}' + (': ' + ', '.join(reasons) if reasons else '')


class QualityCanvas(QWidget):
    colors = ('#49c590', '#edae49', '#f07178')

    def __init__(self, plot):
        super().__init__(plot)
        self.plot = plot
        self._cache_key = None
        self._cache_pixmap = None
        self._cache_rect = None
        self.setMinimumHeight(160)
        self.setMouseTracking(True)
        self.setAccessibleName('Frame quality graph and exclusion mask')

    def plot_rect(self):
        ticks = self.plot.axis_ticks()
        gutter = max(48, max(self.fontMetrics().horizontalAdvance(f'{v:.3g}') for v in ticks) + 12)
        return QRectF(gutter, 22, max(1, self.width() - gutter - 18), max(1, self.height() - 66))

    def _render_static_graph(self, rect):
        pixmap = QPixmap(self.size())
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(pixmap.rect(), QColor('#17212b'))
        plot = self.plot
        painter.setPen(QColor('#cbd5df'))
        if plot.selection is None or not len(plot.order):
            painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, 'No validated frame quality loaded')
            painter.end()
            return pixmap
        painter.drawText(QRectF(8, 1, self.width()-16, 20), Qt.AlignmentFlag.AlignLeft,
                         plot.axis_title())
        for value in plot.axis_ticks():
            y = rect.bottom() - plot.axis_fraction(value) * rect.height()
            painter.setPen(QColor('#33414f'))
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            painter.setPen(QColor('#cbd5df'))
            painter.drawText(QRectF(1, y-9, rect.left()-9, 18), Qt.AlignmentFlag.AlignRight, f'{value:.3g}')

        order = plot.order
        n = len(order)
        # Aggregate only within display columns. Preserve each class's extrema
        # and mask marks, so a single rejected frame never disappears in a mean.
        columns = max(1, int(rect.width()))
        xbins = np.minimum(columns-1, (np.arange(n) * columns / max(n-1, 1)).astype(int))
        scores = plot.quality_position(plot.selection.measurements[order, 0])
        if plot.enabled:
            states = np.where(~plot.selection.accepted[order], 2, np.where(plot.selected[order], 0, 1))
            colors = self.colors
        else:
            states = np.zeros(n, dtype=int)
            colors = ('#9aabbc',)
        painter.save()
        painter.setClipRect(rect.adjusted(-2, -2, 2, 14))
        # Per column and class: the score range and how many frames it holds. Within a
        # column the class with most frames is drawn last, so a few screened frames
        # spread over the range (thousands of frames per column in a long set) cannot
        # paint over it; they stay visible beyond it and in the mask lanes below.
        lo = np.full((len(colors), columns), np.inf)
        hi = np.full((len(colors), columns), -np.inf)
        count = np.zeros((len(colors), columns))
        present = np.zeros((len(colors), columns), dtype=bool)
        present[states, xbins] = True
        for state in range(len(colors)):
            measured = (states == state) & np.isfinite(scores)
            np.minimum.at(lo[state], xbins[measured], scores[measured])
            np.maximum.at(hi[state], xbins[measured], scores[measured])
            np.add.at(count[state], xbins[measured], 1)
        pens = [QPen(QColor(color), 1.5) for color in colors]
        col_scale = rect.width() / max(columns - 1, 1)
        for col in np.flatnonzero(count.sum(0)):
            x = rect.left() + col * col_scale
            for state in np.argsort(count[:, col], kind='stable'):
                if not count[state, col]:
                    continue
                painter.setPen(pens[state])
                y1, y2 = (rect.bottom() - value * rect.height() for value in (lo[state, col], hi[state, col]))
                painter.drawLine(QPointF(x, y1), QPointF(x, y2))
                painter.drawPoint(QPointF(x, y1))
        for state, pen in enumerate(pens):
            painter.setPen(pen)
            # Separate lanes keep overlapping mask classes visible.
            y = rect.bottom() + 4 + state * 3
            for col in np.flatnonzero(present[state]):
                x = rect.left() + col * col_scale
                painter.drawLine(QPointF(x, y), QPointF(x, y+2))
        if plot.brightness is not None and plot.brightness_control.isChecked():
            self._draw_brightness(painter, rect, plot.brightness[order], xbins, columns)
        painter.restore()
        position = None if plot.cutoff is None else float(plot.quality_position(plot.cutoff))
        if position is not None and 0 <= position <= 1:  # An absolute cutoff may lie outside the axis.
            y = rect.bottom() - position * rect.height()
            painter.setPen(QPen(QColor('#f4e285'), 1.5, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            painter.drawText(QRectF(rect.right()-190, y-18, 185, 17), Qt.AlignmentFlag.AlignRight,
                             plot.cutoff_label)
        painter.setPen(QColor('#cbd5df'))
        bottom = QRectF(rect.left(), rect.bottom()+16, rect.width(), 20)
        painter.drawText(bottom, Qt.AlignmentFlag.AlignLeft, '1')
        painter.drawText(bottom, Qt.AlignmentFlag.AlignRight, f'{n:,}')
        painter.drawText(bottom, Qt.AlignmentFlag.AlignCenter,
                         'Quality rank (best first)' if plot.order_control.currentIndex() else 'Frame number (capture order)')
        painter.end()
        return pixmap

    def paintEvent(self, event):
        plot = self.plot
        key = (self.width(), self.height(), plot._graph_version)
        if key != self._cache_key or self._cache_pixmap is None:
            rect = self.plot_rect()
            self._cache_pixmap = self._render_static_graph(rect)
            self._cache_rect = rect
            self._cache_key = key
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._cache_pixmap)
        if plot.preview_index is not None and plot.selection is not None and len(plot.order):
            n = len(plot.order)
            idx = int(plot.preview_index)
            if 0 <= idx < n:
                rank = int(plot.quality_ranks[idx]) - 1 if plot.order_control.currentIndex() else idx
                rect = self._cache_rect
                painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                x = rect.left() + rank / max(n - 1, 1) * rect.width()
                painter.setPen(QPen(QColor('#ffffff'), 1, Qt.PenStyle.DotLine))
                painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()+12))
                score = plot.quality_position(plot.selection.measurements[idx, 0])
                if np.isfinite(score):
                    painter.setBrush(QColor('#ffffff'))
                    painter.drawEllipse(QPointF(x, rect.bottom()-score*rect.height()), 3, 3)

    def _draw_brightness(self, painter, rect, values, xbins, columns):
        """Column means on a scale from zero to at least 125% of the median."""
        finite = np.isfinite(values)
        if not finite.any():
            return
        total, count = np.zeros(columns), np.zeros(columns)
        np.add.at(total, xbins[finite], values[finite])
        np.add.at(count, xbins[finite], 1)
        top = max(1.25, float(np.max(values[finite])))
        color = QColor('#7fb8ff')
        painter.setPen(QPen(color, 1.2))
        previous = None
        for col in range(columns):
            if not count[col]:
                previous = None
                continue
            point = QPointF(rect.left() + col * rect.width() / max(columns-1, 1),
                            rect.bottom() - total[col] / count[col] / top * rect.height())
            if previous is not None:
                painter.drawLine(previous, point)
            previous = point
        painter.drawText(QRectF(rect.right()-260, rect.top()+2, 255, 17), Qt.AlignmentFlag.AlignRight,
                         f'Disc brightness · 0–{100 * top:.0f}% of median')

    def frame_at(self, position):
        rect = self.plot_rect()
        if (self.plot.selection is None or not len(self.plot.order)
                or not rect.adjusted(0, 0, 0, 12).contains(position)):
            return None
        rank = round((position.x() - rect.left()) / rect.width() * (len(self.plot.order)-1))
        return int(self.plot.order[rank])

    def mousePressEvent(self, event):
        index = self.frame_at(event.position())
        if event.button() == Qt.MouseButton.LeftButton and self.plot.browsing_enabled and index is not None:
            self.plot.frameRequested.emit(index)
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        index = self.frame_at(event.position())
        if index is None:
            QToolTip.hideText()
            return
        QToolTip.showText(event.globalPosition().toPoint(), self.plot.frame_description(index), self)

    def leaveEvent(self, event):
        QToolTip.hideText()
        super().leaveEvent(event)


class FrameImage(QWidget):
    """Fit the selected frame without letting its dimensions resize the layout."""
    def __init__(self):
        super().__init__()
        self.image = QImage()
        self.setMinimumHeight(120)
        self.setAccessibleName('Selected capture frame')

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor('#101820'))
        if not self.image.isNull():
            size = self.image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
            target = QRectF((self.width()-size.width())/2, (self.height()-size.height())/2,
                            size.width(), size.height())
            painter.drawImage(target, self.image)
