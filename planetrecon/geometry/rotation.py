"""Offline sidereal rotation presets; camera orientation remains observational."""
import math
from pathlib import Path
import re

# JPL Solar System Dynamics, Planetary Physical Parameters, retrieved 2026-09-10.
# Signed sidereal days; Venus and Uranus rotate retrograde relative to the
# conventional north pole. These are bulk/body periods, not cloud-wind fits.
SOURCE_URL = 'https://ssd.jpl.nasa.gov/planets/phys_par.html'
PERIOD_DAYS = {
    'mercury': 58.6462,
    'venus': -243.018,
    'mars': 1.02595676,
    'jupiter': .41354,
    'saturn': .44401,
    'uranus': -.71833,
    'neptune': .67125,
}


# Targets whose surface fills the frame: no limb to find and no rotation to model within
# a capture (the Moon turns 0.008 degrees a minute). They share the preset list so a
# capture name can choose them; screening then scores the whole frame.
SURFACE_TARGETS = {'moon': 'Moon (surface fills frame)'}
PRESETS = (*PERIOD_DAYS, *SURFACE_TARGETS)


def is_surface_target(planet):
    return planet in SURFACE_TARGETS


def preset_label(planet):
    return SURFACE_TARGETS.get(planet, planet.title())


def rotation_preset(planet, *, reverse=False, radius_px=None):
    period = PERIOD_DAYS[planet]
    rate = 2*math.pi / (period*86400) * (-1 if reverse else 1)
    return {
        'origin': 'planet_preset', 'planet': planet, 'source': SOURCE_URL,
        'sidereal_period_days': period, 'surface_rate_rad_s': rate,
        'reversed': reverse, 'equatorial_radius_px': radius_px,
        'equator_on_speed_px_s': None if radius_px is None else abs(rate)*radius_px,
        'note': 'Bulk sidereal rotation, not measured cloud motion. Pole orientation and viewing latitude '
                'are separate inputs. Positive rate is prograde: with the pole at PA 0 (north up) central '
                'texture moves right in an unmirrored image; reverse only for a mirrored image. Radius scales pixel motion, not the period.',
    }


def planet_from_capture_name(path):
    """Identify explicit planet tokens in the basename; never guess from pixels.

    FireCapture commonly uses Jup/Sat. Limit abbreviations to those unambiguous
    capture conventions; e.g. 'Mar' could instead name a calendar month.
    """
    tokens = set(re.findall(r'[a-z]+', Path(path).stem.lower()))
    aliases = {**{planet: planet for planet in PERIOD_DAYS}, 'jup': 'jupiter', 'sat': 'saturn',
               'moon': 'moon', 'lunar': 'moon'}
    matches = {aliases[token] for token in tokens if token in aliases}
    return next(iter(matches)) if len(matches) == 1 else None
