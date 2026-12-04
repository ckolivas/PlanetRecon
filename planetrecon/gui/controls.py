"""Human-facing configuration controls; values remain in engine units on commit."""
from dataclasses import replace
import math
from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
    QDoubleSpinBox, QLineEdit, QPushButton, QScrollArea, QSpinBox, QTabWidget, QToolButton, QWidget,
)


from planetrecon.gui.common import read_widget_state, restore_widget_state
from planetrecon.gui.help import CONTROL_HELP

# Line-edit keys whose edits are tracked as manual geometry overrides.
GEOMETRY_HELP = ('Preprocess applies calculated geometry. Manual edits apply until the next Preprocess, '
                 'Use calculated values or capture; only Flip pole and Reverse preset rotation direction carry over.')
_GEOMETRY_EDIT_KEYS = frozenset({
    'reference_epoch_s', 'field_angle0_rad', 'field_rate_rad_s', 'surface_rate_rad_s',
    'field_center_x', 'field_center_y', 'equatorial_radius_px', 'flattening',
    'pole_pa_rad', 'sub_obs_lat_rad', 'sub_obs_lon0_rad',
    'ring_inner_radius_px', 'ring_outer_radius_px', 'ring_transmission',
    'sun_lon_rad', 'sun_lat_rad', 'moon_x', 'moon_y', 'moon_radius_px',
    'moon_vx_px_s', 'moon_vy_px_s',
})



# Motion models (config ``geometry_mode``) and what each compensates.
MOTION_MODELS = {
    'none': 'None',
    'field': 'Field rotation',
    'surface': 'Globe spin',
    'combined': 'Globe spin + field rotation',
    'saturn': 'Saturn: globe spin, rings + field rotation',
}

class ConfigControls(QTabWidget):
    def __init__(self, config, *, dialog_directory=None, remember_directory=None):
        super().__init__()
        self.dialog_directory = dialog_directory
        self.remember_directory = remember_directory
        self.base = config
        self.fields = {}
        self.angular = set()
        self.geometry_manual = set()
        self.geometry_auto = {}
        self.calculated_geometry = {}
        self.pole_flipped = False
        self.capture_planet_path = None
        self.planet_choice_manual = config.rotation_planet is not None
        self.setting_capture_planet = False
        capture = self._tab('Capture')
        self._choice(capture, 'device', 'Device', ['auto', 'cpu', 'gpu'])
        self._integer(capture, 'threads', 'CPU threads', 1, 32)
        self._integer(capture, 'batch_frames', 'Frames per batch', 1, 4096)
        self._number(capture, 'max_ram_bytes', 'Linux CPU process cap (MiB; blank = default)')
        if config.max_ram_bytes is not None:
            self.fields['max_ram_bytes'].setText(str(config.max_ram_bytes / 1024**2))
        self._number(capture, 'max_vram_bytes', 'CUDA tensor budget (MiB; blank = default)')
        if config.max_vram_bytes is not None:
            self.fields['max_vram_bytes'].setText(str(config.max_vram_bytes / 1024**2))
        capture.addRow(QLabel('CPU cap includes mapped libraries; excludes this UI.\nCUDA cap excludes driver/library memory.\nSurface, combined and Saturn motion support CUDA float64.'))
        # Where the region lies (see place_region): None centres it. The frame it is placed on
        # is the current capture's (width, height), None until one is read.
        self.region_place = self.region_frame = None
        region = QLineEdit()
        region.setPlaceholderText('Whole frame')
        self.fields['region'] = region
        capture.addRow('Stacking region (width, height)', region)
        self.region_offset = QLabel()
        capture.addRow('Offset from centre (x, y)', self.region_offset)
        region.textEdited.connect(self._centre_region)
        region.textChanged.connect(self.show_region_offset)
        self.set_region(config.region)
        self._choice(capture, 'bayer_override', 'Raw colour override', [None, 'mono', 'RGGB', 'GRBG', 'GBRG', 'BGGR'])
        self._choice(capture, 'endian_override', 'Byte order override', [None, 'little', 'big'])
        self._choice(capture, 'endian_convention', 'SER byte-order convention', ['ecosystem', 'spec'])
        self._check(capture, 'recover_complete_frames', 'Recover complete frames')
        self._check(capture, 'reject_saturated', 'Reject saturated frames')
        self._check(capture, 'transparency_compensation', 'Compensate variable transparency')
        self._check(capture, 'moon_stacking', 'Stack moons separately')
        self._check(capture, 'centre_target', 'Centre the target')
        self._decimal(capture, 'drizzle', 'Drizzle', 1., 3., .1)
        self.fields['drizzle'].setSpecialValueText('1.0 (off)')
        self._check(capture, 'normalise_brightness', 'Normalise brightness')
        self._integer(capture, 'normalise_percent', 'Normalise brightness (%)', 1, 100)
        self.fields['normalise_percent'].setEnabled(config.normalise_brightness)
        self.fields['normalise_brightness'].toggled.connect(self.fields['normalise_percent'].setEnabled)
        self._integer(capture, 'ap_size', 'Alignment point size (pixels)', 16, 256)
        self.fields['ap_size'].setSingleStep(8)
        self._check(capture, 'fourier_weighting', 'Fourier (frequency-domain) weighting')
        self._number(capture, 'fourier_power', 'Fourier weighting power')
        self.fields['fourier_power'].setEnabled(config.fourier_weighting)
        self.fields['fourier_weighting'].toggled.connect(self.fields['fourier_power'].setEnabled)
        self._choice(capture, 'frame_selection_mode', 'Optional frame selection',
                     ['quality_range', 'frame_count'])
        mode = self.fields['frame_selection_mode']
        mode.setItemText(0, 'Quality range')
        mode.setItemText(1, 'Frame count')
        self._integer(capture, 'stack_percent', 'Upper quality range (%)', 1, 100)
        self.stack_percent_label = capture.labelForField(self.fields['stack_percent'])
        mode.currentIndexChanged.connect(self._selection_mode_changed)
        self._selection_mode_changed()
        self._integer(capture, 'reference_index', 'Reference frame (0 = automatic)', 0, 2**31-1)
        self._number(capture, 'max_shift_px', 'Maximum shift (px)')
        self._number(capture, 'cadence_s', 'Cadence (s; blank = timestamps)')
        self._number(capture, 'exposure_s', 'Exposure (s; blank = recorded)')
        cal = self._tab('Calibration')
        label = QLabel('NPY tables must match the raw detector shape.\nDark is already exposure-scaled; flat is positive.\nCFA tables stay on the raw pixel lattice.')
        label.setWordWrap(True)
        cal.addRow(label)
        for name in ('bias', 'dark', 'flat'):
            row = QWidget()
            layout = QHBoxLayout(row)
            layout.setContentsMargins(0, 0, 0, 0)
            edit = QLineEdit(getattr(config, name+'_path') or '')
            edit.setPlaceholderText('No table')
            self.fields[name+'_path'] = edit
            button = QPushButton('…')
            button.setToolTip(f'Choose the {name} calibration NPY table for the next run. The array must match the raw detector frame shape.')
            button.setMaximumWidth(30)
            button.clicked.connect(lambda checked=False, e=edit: self._choose_table(e))
            layout.addWidget(edit)
            layout.addWidget(button)
            cal.addRow(name.title(), row)
        self._number(cal, 'gain_e_per_adu', 'Gain (e−/ADU)')
        self._number(cal, 'read_noise_e', 'Read noise (e−; metadata)')
        self._number(cal, 'saturate_adu', 'Saturation threshold (ADU)')
        cal.addRow(QLabel('Blank gain preserves ADU / approximate noise.'))
        geo = self._tab('Geometry')
        self.geometry_estimate_text = GEOMETRY_HELP
        self._choice(geo, 'geometry_mode', 'Motion model', list(MOTION_MODELS))
        for index, label in enumerate(MOTION_MODELS.values()):
            self.fields['geometry_mode'].setItemText(index, label)
        self.motion_model_label = geo.labelForField(self.fields['geometry_mode'])
        self._choice(geo, 'motion_reference', 'Automatic motion reference', ['midpoint', 'best'])
        self.fields['motion_reference'].setItemText(0, 'Good frames near capture midpoint')
        self.fields['motion_reference'].setItemText(1, 'Best frames across capture')
        from planetrecon.geometry.rotation import PRESETS, preset_label
        self._choice(geo, 'rotation_planet', 'Planet rotation preset', [None, *PRESETS])
        self.fields['rotation_planet'].setItemText(0, 'Measured / manual rate')
        for index, planet in enumerate(PRESETS, 1):
            self.fields['rotation_planet'].setItemText(index, preset_label(planet))
        self.planet_identification_label = QLabel('A clear planet name in the capture filename selects its rotation preset. Manual choices are preserved.')
        self.planet_identification_label.setWordWrap(True)
        geo.addRow(self.planet_identification_label)
        self._check(geo, 'reverse_rotation', 'Reverse preset rotation direction')
        self.rotation_label = QLabel()
        self.rotation_label.setWordWrap(True)
        geo.addRow(self.rotation_label)
        for key, label in [
            ('reference_epoch_s', 'Output epoch (s from start)'),
            ('field_angle0_rad', 'Reference field angle (°)'),
            ('field_rate_rad_s', 'Field rate (°/s; blank = fit)'),
            ('surface_rate_rad_s', 'Surface rate override (°/s; blank = preset/estimate)'),
            ('field_center_x', 'Centre x (px)'), ('field_center_y', 'Centre y (px)'),
            ('equatorial_radius_px', 'Globe equatorial radius (px)'), ('flattening', 'Globe flattening'),
            ('pole_pa_rad', 'Pole position angle (°)'), ('sub_obs_lat_rad', 'Planet-facing latitude override (°; blank = auto)'),
            ('sub_obs_lon0_rad', 'Reference longitude (°)'),
        ]:
            self._number(geo, key, label, angular=key.endswith(('_rad', '_rad_s')))
            if key == 'pole_pa_rad':
                self.flip_pole_button = QPushButton('Flip pole 180° (north / south)')
                self.flip_pole_button.setCheckable(True)
                self.flip_pole_button.setToolTip(
                    'Add 180° to the pole position angle, wrapped to 0–360°, when '
                    'preprocessing identifies the opposite pole. Uses the existing '
                    'surface rate, including manual overrides. The flip stays on for '
                    'calculated values, Preprocess, new captures and Batch until it is '
                    'undone. The checked button says Pole flipped while the flip is active. '
                    'Click again to restore the original orientation. Typing a new '
                    'pole angle clears the flip indicator and sets a new starting angle.')
                self.flip_pole_button.clicked.connect(self._flip_pole)
                self.fields[key].textChanged.connect(self._pole_angle_changed)
                geo.addRow('', self.flip_pole_button)
        self.calculated_values_button = QPushButton('Use calculated values')
        self.calculated_values_button.setEnabled(False)
        self.calculated_values_button.setToolTip(
            'Restore all available calculated geometry values, including the output '
            'midpoint and Saturn ring sizes, and clear their manual overrides.')
        self.calculated_values_button.clicked.connect(self.use_calculated_values)
        geo.addRow(self.calculated_values_button)
        geo.addRow(QLabel('Centre anchors tracking; rates are rigid.\nSaturn moon tracks keep a fixed centre. Exposure uses its midpoint.'))
        sat = self._tab('Saturn')
        sat.addRow(QLabel('Preprocess measures globe/ring radii when resolved.\nViewing latitude comes from SER UTC or a Geometry override.'))
        for key, label in [
            ('ring_inner_radius_px', 'Inner ring radius (px)'), ('ring_outer_radius_px', 'Outer ring radius (px)'),
            ('ring_transmission', 'Ring transmission (0–1)'), ('sun_lon_rad', 'Sun longitude (°)'),
            ('sun_lat_rad', 'Sun latitude (°)'), ('moon_x', 'Moon x (px)'), ('moon_y', 'Moon y (px)'),
            ('moon_radius_px', 'Moon mask radius (px)'), ('moon_vx_px_s', 'Moon velocity x (px/s)'),
            ('moon_vy_px_s', 'Moon velocity y (px/s)'),
        ]:
            self._number(sat, key, label, angular=key.endswith(('_rad', '_rad_s')))
        self.saturn_page = self.widget(3)
        self.fields['geometry_mode'].currentIndexChanged.connect(self._mode_changed)
        self._mode_changed()
        for key, edit in self.fields.items():
            edit.setToolTip(CONTROL_HELP[key])
            if isinstance(edit, QLineEdit) and key in _GEOMETRY_EDIT_KEYS:
                edit.textEdited.connect(lambda text, key=key: self._geometry_edited(key))
        self.fields['rotation_planet'].currentIndexChanged.connect(self._rotation_changed)
        self.fields['rotation_planet'].currentIndexChanged.connect(self._planet_choice_changed)
        self.fields['rotation_planet'].activated.connect(self._planet_choice_changed)
        self.fields['reverse_rotation'].toggled.connect(self._rotation_changed)
        for key in ('surface_rate_rad_s', 'equatorial_radius_px'):
            self.fields[key].textChanged.connect(self._rotation_changed)
        self._rotation_changed()
        self._set_geometry_help(self.geometry_estimate_text)
        for index, text in enumerate((
                'Input interpretation, processing device, memory and frame handling.',
                'Optional detector calibration tables and intensity units.',
                'Field rotation and globe surface geometry.',
                'Ring, illumination and moon-mask settings for the Saturn motion model.')):
            self.setTabToolTip(index, text)
        for button in self.tabBar().findChildren(QToolButton):
            if button.objectName() == 'ScrollLeftButton':
                button.setToolTip('Scroll the settings tabs to the left.')
            elif button.objectName() == 'ScrollRightButton':
                button.setToolTip('Scroll the settings tabs to the right.')

    def _planet_choice_changed(self, value=None):
        if not self.setting_capture_planet:
            self.planet_choice_manual = True
            self.planet_identification_label.setText('Manual planet selection; capture names will not replace it.')

    def suggest_capture_planet(self, path):
        """Apply a filename hint once per capture, preserving explicit choices."""
        from planetrecon.geometry.rotation import planet_from_capture_name
        path = str(path)
        if self.capture_planet_path == path or self.planet_choice_manual:
            return
        self.capture_planet_path = path
        planet = planet_from_capture_name(path)
        self.setting_capture_planet = True
        try:
            chooser = self.fields['rotation_planet']
            chooser.setCurrentIndex(chooser.findData(planet))
        finally:
            self.setting_capture_planet = False
        from planetrecon.geometry.rotation import is_surface_target, preset_label
        self.planet_identification_label.setText(
            f'{preset_label(planet)} selected from the capture filename: frames are scored over the whole field.'
            if is_surface_target(planet) else
            f'{planet.title()} preset selected from the capture filename; review the planet and apparent rotation direction.'
            if planet is not None else
            'Capture filename does not identify one planet. Select a planet preset or supply a measured/manual rate for surface motion.')

    def _rotation_changed(self, value=None):
        from planetrecon.geometry.rotation import is_surface_target, preset_label, rotation_preset
        planet = self.fields['rotation_planet'].currentData()
        surface = is_surface_target(planet)
        mode = self.fields['geometry_mode']
        if surface:
            # A surface filling the frame has no disc to derotate: ordinary stacking only.
            mode.setCurrentIndex(mode.findData('none'))
        mode.setEnabled(not surface)
        if surface:
            mode.setToolTip('The surface fills the frame: frames are aligned without a motion model.')
            self.fields['reverse_rotation'].setEnabled(False)
            self.rotation_label.setText(
                f'{preset_label(planet)}: frames are screened by sharpness over the whole field, with no limb, '
                'shape or rotation; Motion model is None. Alignment points follow the surface detail.')
            return
        self._set_geometry_help(self.geometry_estimate_text)
        if planet is not None and 'sub_obs_lat_rad' in self.geometry_auto:
            # Previous image-only discovery assumed an equator-on view. Its
            # latitude and dependent prefills must not mask automatic geometry.
            self._reset_auto_fields(('sub_obs_lat_rad', 'field_rate_rad_s', 'pole_pa_rad', 'flattening'))
            self.geometry_auto.pop('sub_obs_lat_rad', None)
        edit = self.fields['surface_rate_rad_s']
        old = self.geometry_auto.get('surface_rate_rad_s')
        if (planet is not None and old is not None and edit.text() == old
                and 'surface_rate_rad_s' not in self.geometry_manual):
            self.geometry_auto.pop('surface_rate_rad_s')
            edit.clear()
        self.fields['reverse_rotation'].setEnabled(planet is not None)
        if planet is None:
            self.rotation_label.setText('Use a measured or manually entered rate. A preset can supply rotation when bands do not reveal motion.')
            return
        try:
            radius = float(self.fields['equatorial_radius_px'].text()) if self.fields['equatorial_radius_px'].text().strip() else None
            detail = rotation_preset(planet, reverse=self.fields['reverse_rotation'].isChecked(), radius_px=radius)
            rate = math.degrees(detail['surface_rate_rad_s'])
            scale = (f' Equator-on motion scale: {detail["equator_on_speed_px_s"]:.5g} px/s.'
                     if radius is not None else ' Set or measure the globe radius for the pixel-motion scale.')
            override = ' The explicit rate below overrides this preset.' if edit.text().strip() else ''
            self.rotation_label.setText(f'{planet.title()}: {abs(detail["sidereal_period_days"])*24:.7g} h sidereal period; {rate:.7g} °/s.'
                + scale + override + ' Bulk rotation, not a texture measurement. Check pole orientation and apparent direction; cloud winds may differ.')
        except ValueError:
            self.rotation_label.setText('Enter a numeric globe radius to show the preset pixel-motion scale.')

    def _selection_mode_changed(self):
        self.stack_percent_label.setText(
            'Upper quality range (%)' if self.fields['frame_selection_mode'].currentData() == 'quality_range'
            else 'Best retained frames (%)')

    def _tab(self, name):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        layout = QFormLayout(body)
        layout.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        scroll.setWidget(body)
        self.addTab(scroll, name)
        return layout

    def _choice(self, form, key, label, choices):
        edit = QComboBox()
        for value in choices:
            edit.addItem('Header / automatic' if value is None else value, value)
        edit.setCurrentIndex(choices.index(getattr(self.base, key)))
        self.fields[key] = edit
        form.addRow(label, edit)

    def _integer(self, form, key, label, low, high):
        edit = QSpinBox()
        edit.setRange(low, high)
        edit.setValue(getattr(self.base, key))
        self.fields[key] = edit
        form.addRow(label, edit)

    def _decimal(self, form, key, label, low, high, step):
        edit = QDoubleSpinBox()
        edit.setDecimals(1)
        edit.setRange(low, high)
        edit.setSingleStep(step)
        edit.setValue(getattr(self.base, key))
        self.fields[key] = edit
        form.addRow(label, edit)

    def _check(self, form, key, label):
        edit = QCheckBox(label)
        edit.setChecked(getattr(self.base, key))
        self.fields[key] = edit
        form.addRow(edit)

    def _number(self, form, key, label, angular=False):
        value = getattr(self.base, key)
        if angular:
            self.angular.add(key)
            if value is not None:
                value = math.degrees(value)
        edit = QLineEdit('' if value is None else repr(value))
        edit.setPlaceholderText('Optional')
        self.fields[key] = edit
        form.addRow(label, edit)

    def _reset_auto_fields(self, keys, defaults=None, *, skip=()):
        """Reset unmodified auto-filled geometry fields in ``keys`` back to config defaults."""
        if defaults is None:
            from planetrecon.reconstruction import ReconstructionConfig
            defaults = ReconstructionConfig()
        for key in keys:
            if key in skip or key in self.geometry_manual:
                continue
            old = self.geometry_auto.get(key)
            if old is not None and self.fields[key].text() == old:
                self.geometry_auto.pop(key)
                self._reset(key, defaults)

    def _mode_changed(self):
        if (self.fields['geometry_mode'].currentData() == 'saturn'
                and 'sub_obs_lat_rad' in self.geometry_auto):
            from planetrecon.geometry.discovery import SATURN_VIEW_DEPENDENT_KEYS
            self._reset_auto_fields(SATURN_VIEW_DEPENDENT_KEYS)
            # A user-supplied replacement latitude is retained, but it must not
            # leave dependent auto rates from the old assumption attached.
            self.geometry_auto.pop('sub_obs_lat_rad', None)
            self._set_geometry_help('Saturn uses automatic viewing latitude from SER UTC, or a manual override; the assumed equator-on view and dependent motion prefills were cleared. User edits are preserved.')
        self.saturn_page.setEnabled(self.fields['geometry_mode'].currentData() == 'saturn')

    def _choose_table(self, edit):
        directory = self.dialog_directory() if self.dialog_directory else ''
        path, _ = QFileDialog.getOpenFileName(edit, 'Calibration table', directory, 'NumPy table (*.npy)')
        if path:
            edit.setText(path)
            if self.remember_directory:
                self.remember_directory(Path(path).parent)

    def settings_state(self):
        """Save displayed values, including inactive controls and manual intent."""
        return dict(fields=read_widget_state(self.fields), geometry_auto=dict(self.geometry_auto),
                    geometry_manual=sorted(self.geometry_manual),
                    pole_flipped=self.pole_flipped,
                    region_place=None if self.region_place is None else list(self.region_place),
                    planet_choice_manual=self.planet_choice_manual)

    def restore_settings(self, state):
        if not isinstance(state, dict) or not isinstance(state.get('fields'), dict):
            raise ValueError('invalid saved controls')
        self.geometry_auto = {}
        self.calculated_geometry.clear()
        self._update_calculated_button()
        # Settings saved before Fourier weighting kept the old 50% default; with
        # it, the default is 100% and the weighting decides each frame's share.
        skip = ('stack_percent',) if 'fourier_weighting' not in state['fields'] else ()
        restore_widget_state(self.fields, state['fields'], skip=skip)
        self._restore_region(state.get('region_place'))
        self._mode_changed()
        self._selection_mode_changed()
        self.fields['normalise_percent'].setEnabled(self.fields['normalise_brightness'].isChecked())
        self.fields['fourier_power'].setEnabled(self.fields['fourier_weighting'].isChecked())
        self._rotation_changed()
        auto = state.get('geometry_auto', {})
        manual = state.get('geometry_manual', [])
        if not isinstance(auto, dict) or not isinstance(manual, list):
            raise ValueError('invalid saved geometry intent')
        self.geometry_auto = {k: v for k, v in auto.items()
                              if k in self.fields and isinstance(v, str)}
        self.geometry_manual = {k for k in manual if isinstance(k, str) and k in self.fields}
        self.planet_choice_manual = bool(state.get('planet_choice_manual', False))
        self._show_pole_flip(state.get('pole_flipped') is True)
        self.capture_planet_path = None

    def configuration_surface_target(self):
        from planetrecon.geometry.rotation import is_surface_target
        return is_surface_target(self.fields['rotation_planet'].currentData())

    def configuration(self):
        values = {}
        saturn = self.fields['geometry_mode'].currentData() == 'saturn'
        saturn_defaults = dict(ring_inner_radius_px=None, ring_outer_radius_px=None,
            sun_lon_rad=None, sun_lat_rad=None, moon_x=None, moon_y=None, moon_radius_px=None,
            ring_transmission=.35, moon_vx_px_s=0., moon_vy_px_s=0.)
        # No GUI control: interactive windows always stack with cached screening
        # and local alignment; a scripted window keeps its explicit configuration.
        values.update(frame_preselection=self.base.frame_preselection, local_alignment=self.base.local_alignment)
        for key, edit in self.fields.items():
            if not saturn and key in saturn_defaults:
                values[key] = saturn_defaults[key]
                continue
            if isinstance(edit, QComboBox):
                value = edit.currentData()
            elif isinstance(edit, QSpinBox):
                # Commit typed text even when Run is invoked before focus leaves
                # the editor (for example through a shortcut or automation).
                edit.interpretText()
                value = edit.value()
            elif isinstance(edit, QDoubleSpinBox):
                edit.interpretText()
                value = round(edit.value(), edit.decimals())
            elif isinstance(edit, QCheckBox):
                value = edit.isChecked()
            elif key.endswith('_path'):
                value = edit.text().strip() or None
            elif key == 'region':
                value = self.region()
            else:
                try:
                    value = float(edit.text()) if edit.text().strip() else None
                except ValueError:
                    raise ValueError(f'{key}: enter a number') from None
                if value is not None and key in self.angular:
                    value = math.radians(value)
                if key in ('max_ram_bytes', 'max_vram_bytes') and value is not None:
                    if not math.isfinite(value) or value <= 0:
                        raise ValueError('Memory budget must be positive')
                    value = int(value * 1024**2)
            values[key] = value
        if values['fourier_power'] is None:
            values['fourier_power'] = self.base.fourier_power
        return replace(self.base, **values)

    def wants_midpoint_epoch(self):
        key = 'reference_epoch_s'
        if key in self.geometry_manual:
            return False
        text = self.fields[key].text()
        try:
            value = float(text)
        except ValueError:
            return False
        return value == 0. or text == self.geometry_auto.get(key)

    def prefill_output_epoch(self, timing, *, allow_prefill=True, replace_manual=False):
        self.calculated_geometry.pop('reference_epoch_s', None)
        self._update_calculated_button()
        if not allow_prefill:
            return
        duration = timing.get('duration_s')
        if (timing.get('status') != 'available' or not isinstance(duration, (int, float))
                or not math.isfinite(duration) or duration < 0):
            return
        text = format(duration / 2., '.12g')
        self.calculated_geometry['reference_epoch_s'] = text
        if replace_manual or self.wants_midpoint_epoch():
            self.fields['reference_epoch_s'].setText(text)
            self.geometry_auto['reference_epoch_s'] = text
            self.geometry_manual.discard('reference_epoch_s')
        self._update_calculated_button()

    def _fill(self, key, text):
        """Set a geometry value as calculated or default; only typing clears the pole flip."""
        flipped = self.pole_flipped
        self.fields[key].setText(text)
        self._show_pole_flip(flipped)

    def _reset(self, key, defaults):
        """Set a geometry value to its default; a flipped default pole stays replaceable by a calculated one."""
        value = getattr(defaults, key)
        if key == 'pole_pa_rad' and self.pole_flipped:
            value = self._oriented_pole({}, value)
        text = '' if value is None else str(math.degrees(value) if key in self.angular else value)
        self._fill(key, text)
        if key == 'pole_pa_rad' and self.pole_flipped:
            self.geometry_auto[key] = text

    def _oriented_pole(self, estimate, value):
        """A calculated pole with the persistent flip. A pole read from an axis has no direction: it takes
        the end preprocessing with default settings chooses, whichever end it was measured with."""
        if (estimate.get('orientation_origin', '').startswith(('silhouette', 'measured ring major axis'))
                and math.cos(value) < 0):
            value += math.pi
        return value + (math.pi if self.pole_flipped else 0.)

    def reset_geometry(self):
        """A new capture: every geometry value returns to its default, ready for that capture's calculated
        values. Flip pole and the preset's rotation direction persist; nothing else does."""
        from planetrecon.reconstruction import ReconstructionConfig
        defaults = ReconstructionConfig()
        self.calculated_geometry.clear()
        self.geometry_auto.clear()
        self.geometry_manual.clear()
        for key in sorted(_GEOMETRY_EDIT_KEYS):
            self._reset(key, defaults)
        self._update_calculated_button()
        self._set_geometry_help(GEOMETRY_HELP)

    def _show_pole_flip(self, flipped):
        self.pole_flipped = flipped
        self.flip_pole_button.setChecked(flipped)
        self.flip_pole_button.setText('Pole flipped 180° — Undo flip' if flipped
                                     else 'Flip pole 180° (north / south)')

    def _pole_angle_changed(self, _text):
        self._show_pole_flip(False)

    def _geometry_edited(self, key):
        self.geometry_manual.add(key)
        self._update_calculated_button()

    def _update_calculated_button(self):
        self.calculated_values_button.setEnabled(any(
            key in self.geometry_manual or self.fields[key].text() != text
            for key, text in self.calculated_geometry.items()))

    def use_calculated_values(self):
        for key, text in self.calculated_geometry.items():
            self.geometry_manual.discard(key)
            self._fill(key, text)
            self.geometry_auto[key] = text
        self._update_calculated_button()
        self._set_geometry_help('Calculated geometry applied. ' + GEOMETRY_HELP.split('. ', 1)[1])

    def _flip_pole(self):
        edit = self.fields['pole_pa_rad']
        try:
            angle = float(edit.text())
            if not math.isfinite(angle):
                raise ValueError
        except ValueError:
            self._show_pole_flip(self.pole_flipped)
            self._set_geometry_help('Enter a finite pole position angle before flipping it.')
            return
        flipped = not self.pole_flipped
        text = format((angle + 180.) % 360., '.12g')
        calculated = self.calculated_geometry.get('pole_pa_rad')
        if calculated:
            self.calculated_geometry['pole_pa_rad'] = format((float(calculated) + 180.) % 360., '.10g')
        if self.geometry_auto.get('pole_pa_rad') == edit.text():
            # A calculated pole stays calculated: later estimates are flipped too.
            self.geometry_auto['pole_pa_rad'] = text
        else:
            self.geometry_manual.add('pole_pa_rad')
            self.geometry_auto.pop('pole_pa_rad', None)
        edit.setText(text)
        self._show_pole_flip(flipped)
        self._update_calculated_button()
        self._set_geometry_help(
            ('Pole direction flipped by 180°. ' if flipped else 'Pole flip undone. ')
            + 'The flip carries over to calculated values, Preprocess, new captures and Batch until undone.')

    def _centre_region(self, *_):
        """A typed size is centred, wherever the region was dragged before."""
        self.region_place = None

    def set_region(self, region, frame=()):
        """Set the region (x, y, width, height), or None, as chosen on ``frame`` (empty: unknown)."""
        self.region_place = None if region is None else (*region[:2], *frame)
        self.fields['region'].setText('' if region is None else f'{region[2]}, {region[3]}')
        self.show_region_offset()

    def region(self):
        """The region (x, y, width, height); None for the whole frame, or a size to be centred
        on a capture that is not known yet. ValueError for text that is not a size or a
        region larger than the frame."""
        from planetrecon.io.region import parse_size, place_region
        size = parse_size(self.fields['region'].text())
        if size is None:
            return None
        if self.region_frame is not None:
            return place_region(size, self.region_frame, self.region_place)
        return None if self.region_place is None else (*self.region_place[:2], *size)

    def place_region(self, frame):
        """Place the region on a capture's (width, height) ``frame``, None if unknown; returns it."""
        self.region_frame = frame
        region = self.region()
        if region is not None:
            if frame is not None and self.region_place is not None and len(self.region_place) == 2:
                self.region_place = (*region[:2], *frame)
            self.fields['region'].setText(f'{region[2]}, {region[3]}')
        self.show_region_offset()
        return region

    def show_region_offset(self, *_):
        from planetrecon.io.region import offset_text
        try:
            region = self.region()
        except ValueError:
            region = None
        if region is not None and self.region_frame is not None:
            self.region_offset.setText(offset_text(region, self.region_frame))
        else:
            self.region_offset.setText('Shown with a capture' if self.fields['region'].text().strip()
                                       and self.region_frame is None else '')

    def _restore_region(self, place):
        """Adopt saved placement; settings from before it was separate hold "x, y, width, height"."""
        from planetrecon.io.region import parse_region
        self.region_place = None
        if (isinstance(place, list) and len(place) in (2, 4)
                and all(type(v) is int and v >= 0 for v in place)):
            self.region_place = tuple(place)
        try:
            self.set_region(parse_region(self.fields['region'].text()))
        except ValueError:  # A size, or blank.
            self.show_region_offset()

    POSITION_KEYS = ('field_center_x', 'field_center_y', 'moon_x', 'moon_y')

    def shift_positions(self, dx, dy):
        """Move entered detector positions by (dx, dy) pixels, as a new stacking region's origin does."""
        for key in self.POSITION_KEYS:
            text = self.fields[key].text().strip()
            try:
                value = float(text)
            except ValueError:
                continue
            value += dx if key.endswith('_x') else dy
            self.fields[key].setText(repr(value))

    def clear_geometry_estimate(self):
        from planetrecon.reconstruction import ReconstructionConfig
        defaults = ReconstructionConfig()
        self.calculated_geometry.clear()
        self._update_calculated_button()
        # setText emits synchronous signals: rotation updates can discard
        # dependent automatic values. Detach the old bookkeeping first so
        # those callbacks cannot mutate the reset's iteration or its intent.
        automatic = self.geometry_auto.copy()
        self.geometry_auto.clear()
        for key, text in automatic.items():
            if key not in self.geometry_manual and self.fields[key].text() == text:
                self._reset(key, defaults)
        self._set_geometry_help(GEOMETRY_HELP)

    def _set_geometry_help(self, text):
        self.geometry_estimate_text = text
        tooltip = CONTROL_HELP['geometry_mode'] + '\n\n' + text
        self.fields['geometry_mode'].setToolTip(tooltip)
        self.motion_model_label.setToolTip(tooltip)

    def prefill_geometry(self, estimate, *, allow_prefill=True, replace_manual=False):
        from planetrecon.reconstruction import ReconstructionConfig
        if self.fields['geometry_mode'].currentData() == 'saturn':
            from planetrecon.geometry.discovery import without_assumed_saturn_view
            estimate = without_assumed_saturn_view(estimate)
        defaults = ReconstructionConfig()
        applicable = estimate.get('applicable', True)
        allow_prefill = allow_prefill and applicable
        self.calculated_geometry = {key: text for key, text in self.calculated_geometry.items()
                                    if key == 'reference_epoch_s'}
        if not allow_prefill:
            self.calculated_geometry.clear()
        allowed = {'field_center_x', 'field_center_y', 'equatorial_radius_px',
                   'pole_pa_rad', 'sub_obs_lat_rad', 'surface_rate_rad_s', 'field_rate_rad_s', 'flattening'}
        if (self.fields['geometry_mode'].currentData() == 'saturn'
                or estimate.get('saturn_geometry', {}).get('status') == 'estimated'):
            allowed.update(('ring_inner_radius_px', 'ring_outer_radius_px'))
        if allow_prefill:
            self._reset_auto_fields(
                ('pole_pa_rad', 'surface_rate_rad_s', 'field_rate_rad_s', 'flattening',
                 'ring_inner_radius_px', 'ring_outer_radius_px'),
                defaults, skip=estimate.get('suggestions', {}),
            )
        if allow_prefill and self.fields['rotation_planet'].currentData() is not None:
            self.calculated_geometry['surface_rate_rad_s'] = ''
        if allow_prefill and estimate.get('viewing_geometry', {}).get('origin') == 'jpl_horizons_geocentric':
            # Blank selects the calculated capture-specific latitude, rather
            # than turning an ephemeris value into a persistent manual input.
            self.calculated_geometry['sub_obs_lat_rad'] = ''
        applied = []
        for key, value in estimate.get('suggestions', {}).items():
            if key == 'surface_rate_rad_s' and self.fields['rotation_planet'].currentData() is not None:
                continue
            if not allow_prefill or key not in allowed or not math.isfinite(value):
                continue
            if key == 'pole_pa_rad':
                value = self._oriented_pole(estimate, value) % (2 * math.pi)
            new_text = format(math.degrees(value) if key in self.angular else value, '.10g')
            self.calculated_geometry[key] = new_text
            if replace_manual:
                applied.append(key)
                continue
            if key in self.geometry_manual:
                continue
            edit = self.fields[key]
            text = edit.text()
            try:
                current = float(text) if text.strip() else None
            except ValueError:
                continue
            if current is not None and key in self.angular:
                current = math.radians(current)
            if text != self.geometry_auto.get(key) and current != getattr(defaults, key):
                continue
            self._fill(key, new_text)
            self.geometry_auto[key] = new_text
            applied.append(key)
        if replace_manual and allow_prefill:
            self.use_calculated_values()
        self._update_calculated_button()
        direction = estimate.get('surface_direction', 'unresolved')
        roll = estimate.get('roll_direction', 'unresolved')
        usage = ('Geometry estimates need refreshing.' if not applicable else
                 'Prefills apply to the next run.' if allow_prefill else
                 'Checkpoint settings retained; estimates are available in result metadata.')
        if allow_prefill and self.fields['rotation_planet'].currentData() is not None:
            usage = ('The selected planet preset supplies rotation even if texture motion is unresolved; '
                     'an explicit surface rate overrides it. Geometry prefills apply to the next run.')
        self._set_geometry_help(
            f'Surface drift: {direction}; image roll: {roll}. {usage}\n'
            + 'Orientation: ' + estimate.get('orientation_origin', 'unresolved') + '. '
            + ' '.join(estimate.get('notes', [])))
        return applied
