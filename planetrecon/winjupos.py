"""WinJUPOS image measurement settings (.ims version 14).

The format is unpublished. This layout was decoded from WinJUPOS files and their .ims.xml
exports; fields of unknown meaning keep what WinJUPOS writes for its own derotated images.
Coordinates are from the image's top-left edge, as here; WinJUPOS displays them 0.5 px less.
"""
from dataclasses import dataclass
from datetime import datetime, timedelta
import math
from pathlib import Path
import struct
from types import SimpleNamespace

import numpy as np

# Uranus and Neptune continue the sequence; no file of theirs was available to check.
BODIES = dict(mercury=1, venus=2, mars=4, jupiter=5, saturn=6, uranus=7, neptune=8)


@dataclass(frozen=True)
class Measurement:
    planet: str
    cx: float
    cy: float
    radius: float
    rotation_rad: float
    note: str = ''


def parse_site(text):
    """(east longitude, latitude) in degrees from "longitude, latitude"; (0, 0) when blank."""
    if not text.strip():
        return 0., 0.
    try:
        lon, lat = (float(v) for v in text.replace('−', '-').split(','))
    except ValueError:
        raise ValueError('WinJUPOS site: enter longitude, latitude in degrees (east and north positive)') from None
    if not (abs(lon) <= 180 and abs(lat) <= 90):
        raise ValueError('WinJUPOS site: longitude must be within ±180° and latitude within ±90°')
    return lon, lat


def windows_path(path):
    """The path as WinJUPOS opens it: Wine maps Z: to the root folder."""
    path = str(Path(path).absolute())
    return 'Z:' + path.replace('/', '\\') if path.startswith('/') else path


def name_parts(stem):
    """(observer, image info) of a WinJUPOS-style name: date-time-observer-info."""
    from planetrecon.io.capture_set import _WINJUPOS_TIME
    match = _WINJUPOS_TIME.search(stem)
    if match is None:
        return '', stem
    observer, dash, info = stem[match.end():].lstrip('-').partition('-')
    return (observer, info) if dash else ('', observer)


def encode(measurement, jd, image_path, *, site=(0., 0.), observer='', info=''):
    m = measurement
    if not all(map(math.isfinite, (jd, m.cx, m.cy, m.radius, m.rotation_rad, *site))) or m.radius <= 0:
        raise ValueError('the image measurement is not finite')
    body = BODIES[m.planet]
    out = b'\x07**IMS**' + struct.pack('<ii3di', 14, body, jd, *site, 0)
    out += struct.pack('<12d', 1, 0, 1, 0, 1, .5, .5, m.cx, m.cy, m.radius, m.rotation_rad, 1)
    out += struct.pack('<2i2d4id', 1, 255, m.cx - .5, m.cy - .5, 1, 70, 0, 0, 1)

    def text(value=''):
        data = value.encode('utf-16-le')
        return b'*WS*' + struct.pack('<i', len(data)) + data
    out += b''.join(map(text, (image_path, observer, '', info, *[''] * 6)))
    block = b'\x07**IJD**' + struct.pack('<ii16xd', 3, body, 1)
    out += b'\x03\0\0\0\x03\0\x41\0\0\0' + block + bytes(104) + text() + block + bytes(105)
    out += b'\x01\0\0\x01' + bytes(11) + struct.pack('<d', 1) + text() + bytes(1)
    return out + struct.pack('<3d4x', -1, -1, -1)


def target_planet(config):
    planet = 'saturn' if config.geometry_mode == 'saturn' else config.rotation_planet
    if planet not in BODIES:
        raise ValueError('choose a planet preset under Geometry' if planet is None else
                         'the surface fills the frame, so there is no disc to measure')
    return planet


def _measurement(planet, cx, cy, radius, axis, config, suggested):
    """``axis`` is Saturn's ring axis in the image; the configured pole picks its north end.
    ``suggested`` is preprocessing's pole, or None."""
    pole = config.pole_pa_rad - (0. if config.geometry_mode == 'surface' else config.field_angle0_rad)
    note = ''
    if planet == 'saturn' and axis is not None:
        pole = axis + (math.pi if math.cos(axis - pole) < 0 else 0.)
    elif suggested is None:
        if config.pole_pa_rad == 0:
            note = 'the pole angle is unknown, so set the rotation in WinJUPOS'
    elif abs(math.sin(config.pole_pa_rad - suggested)) > .02:
        note = (f'rotation uses the Geometry pole angle {math.degrees(config.pole_pa_rad):.1f}°, but '
                f'preprocessing measured {math.degrees(suggested):.1f}°')
    return Measurement(planet, float(cx), float(cy), float(radius), -pole % (2 * math.pi), note)


def measure_stack(result):
    """Measure the stack itself: cached positions belong to another frame, before centring."""
    from planetrecon.geometry.fit import as_luma_plane, fit_globe_disc
    from planetrecon.geometry.saturn_fit import fit_saturn_geometry
    provenance = result.provenance
    if 'config' not in provenance:
        raise ValueError('the stack does not record its settings')
    config = SimpleNamespace(**provenance['config'])
    planet = target_planet(config)
    estimate = provenance.get('preprocessing_cache', {}).get('geometry_estimate', {})
    valid = np.asarray(result.validity)
    plane = as_luma_plane(result.image)
    valid = (valid.all(axis=-1) if valid.ndim == 3 else valid) & np.isfinite(plane)
    if not valid.any():
        raise ValueError('the stack has no valid pixels')
    plane = np.where(valid, plane, np.percentile(plane[valid], 10))
    if planet == 'saturn':
        opening = config.sub_obs_lat_rad
        if opening is None:
            opening = estimate.get('viewing_geometry', {}).get('sub_obs_lat_rad')
        disc = fit_saturn_geometry(plane, opening_rad=opening)
        if not disc['ok']:
            raise ValueError(disc['reason'])
    else:
        disc = fit_globe_disc(plane)
        if not disc['ok'] or disc['method'] != 'limb edges':
            raise ValueError("the planet's limb could not be measured")
    return _measurement(planet, disc['cx'], disc['cy'], disc['semi_major'], disc['pa_rad'], config,
                        estimate.get('suggestions', {}).get('pole_pa_rad'))


def measure_cached(estimate, config):
    """Preprocessing's geometry, in whole-frame capture pixels."""
    planet = target_planet(config)
    values = estimate.get('suggestions', {})
    radius = values.get('equatorial_radius_px', config.equatorial_radius_px)
    limb = (estimate.get('saturn_geometry', {}).get('status') == 'estimated' if planet == 'saturn'
            else estimate.get('centre_origin') == 'limb edges')
    if (not estimate.get('applicable', True) or not limb or radius is None
            or 'field_center_x' not in values or 'field_center_y' not in values):
        raise ValueError(f'preprocessing has no measured disc for {planet.title()}; run Preprocess')
    ox, oy = config.region[:2] if config.region else (0, 0)
    pole = values.get('pole_pa_rad')
    return _measurement(planet, values['field_center_x'] + ox, values['field_center_y'] + oy, radius,
                        None if pole is None else pole - config.field_angle0_rad, config, pole)


def capture_jd(capture, config):
    """UTC Julian date of the capture midpoint, from its timestamps or else its name."""
    from planetrecon.geometry.viewing import capture_epoch_jd
    from planetrecon.io.capture_set import _WINJUPOS_TIME
    from planetrecon.io.source import open_source
    try:
        with open_source(capture, endian_convention=config.endian_convention,
                         endian_override=config.endian_override, bayer_override=config.bayer_override,
                         recover_complete_frames=config.recover_complete_frames) as source:
            return capture_epoch_jd(source, config.cadence_s)
    except ValueError:
        match = _WINJUPOS_TIME.search(Path(capture).stem)
        if match is None:
            raise ValueError('the capture has no UTC time in its timestamps or name') from None
    time = datetime.strptime(f'{match[1]} {match[2]}{match[3]}', '%Y-%m-%d %H%M')
    time += timedelta(seconds=6 * int(match[4]) + 3)  # The named tenth of a minute spans 6 s.
    return 1721425.5 + (time - datetime(1, 1, 1)).total_seconds() / 86400


def write_ims(path, data, *, overwrite=False):
    from planetrecon.export import _publish, _staged_file
    path = Path(path)
    if path.suffix.lower() != '.ims':
        raise ValueError('WinJUPOS measurements need the suffix .ims')
    staged = _staged_file(path, lambda stream: stream.write(data))
    try:
        _publish(staged, path, overwrite)
    finally:
        staged.unlink(missing_ok=True)


def save_stack_ims(result, image, capture, site_text=''):
    """Write measurements beside a saved stack, never replacing any; (path, note)."""
    image = Path(image)
    site = parse_site(site_text)
    measurement = measure_stack(result)
    jd = capture_jd(capture, SimpleNamespace(**result.provenance['config']))
    epoch = result.provenance.get('output_epoch')
    if epoch:
        jd += epoch['offset_from_midpoint_s'] / 86400
    observer, info = name_parts(image.stem)
    data = encode(measurement, jd, windows_path(image), site=site, observer=observer, info=info)
    path, count = image.with_suffix('.ims'), 2
    while True:
        try:
            write_ims(path, data)
            return path, measurement.note
        except FileExistsError:
            path = image.with_name(f'{image.stem}-{count}.ims')
            count += 1


def cached_ims(capture, estimate, config, site_text=''):
    """(file contents, note) for a capture's cached measurements at its midpoint."""
    site = parse_site(site_text)
    measurement = measure_cached(estimate, config)
    observer, info = name_parts(Path(capture).stem)
    return encode(measurement, capture_jd(capture, config), windows_path(capture), site=site,
                  observer=observer, info=info), measurement.note
