"""Orthographic oblate globe: visibility, longitude and sky projection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from planetrecon.geometry.coords import rotate_sky


@dataclass(frozen=True)
class GlobeParams:
    equatorial_radius_px: float
    flattening: float = 0.0
    pole_pa_rad: float = 0.0
    sub_obs_lat_rad: float = 0.0
    sub_obs_lon0_rad: float = 0.0
    surface_rate_rad_s: float = 0.0
    reference_epoch_s: float = 0.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.equatorial_radius_px) or self.equatorial_radius_px <= 0:
            raise ValueError("equatorial_radius_px must be positive and finite")
        if not np.isfinite(self.flattening) or self.flattening < 0.0 or self.flattening >= 1.0:
            raise ValueError("flattening must be in [0, 1)")
        for name in (
            "pole_pa_rad",
            "sub_obs_lat_rad",
            "sub_obs_lon0_rad",
            "surface_rate_rad_s",
            "reference_epoch_s",
        ):
            if not np.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")

        if abs(self.sub_obs_lat_rad) > np.pi / 2:
            raise ValueError("sub_obs_lat_rad must be in [-pi/2, pi/2]")

    @property
    def polar_radius_px(self) -> float:
        return float(self.equatorial_radius_px) * (1.0 - float(self.flattening))

    def sub_obs_lon(self, t_s: float) -> float:
        """Sub-observer east longitude. A positive rate is prograde (counterclockwise seen from
        the north pole), so the longitude facing the observer decreases: with north up the
        surface moves right (toward the image's +x), as an unmirrored image shows it."""
        return float(self.sub_obs_lon0_rad) - float(self.surface_rate_rad_s) * (
            float(t_s) - float(self.reference_epoch_s)
        )


def body_to_obs_matrix(pole_pa_rad: float, sub_obs_lat_rad: float, sub_obs_lon_rad: float) -> np.ndarray:
    """Rotation ``p_obs = R @ p_body``. +z_obs toward the observer, +y_obs north at PA=0."""
    return (
        _rz(-float(pole_pa_rad) - 0.5 * np.pi)
        @ _ry(float(sub_obs_lat_rad) - 0.5 * np.pi)
        @ _rz(-float(sub_obs_lon_rad))
    )


def _rz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _ry(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _lon_lat(x: np.ndarray, y: np.ndarray, z: np.ndarray, a: float, c: float):
    lon = np.arctan2(y, x)
    lat = np.arctan2(z / c, np.hypot(x, y) / a)
    return lon, lat


def globe_hit(
    sx,
    sy,
    globe: GlobeParams,
    t_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Near-side spheroid hit. Returns lon, lat, visible, μ, observer-z."""
    sx = np.asarray(sx, dtype=np.float64)
    sy = np.asarray(sy, dtype=np.float64)
    sx, sy = np.broadcast_arrays(sx, sy)
    shape = sx.shape
    a = float(globe.equatorial_radius_px)
    c = float(globe.polar_radius_px)
    r = body_to_obs_matrix(globe.pole_pa_rad, globe.sub_obs_lat_rad, globe.sub_obs_lon(t_s))
    rt = r.T
    q0 = rt[0, 0] * sx + rt[0, 1] * sy
    q1 = rt[1, 0] * sx + rt[1, 1] * sy
    q2 = rt[2, 0] * sx + rt[2, 1] * sy
    d = rt[:, 2]
    inv_a2 = 1.0 / (a * a)
    inv_c2 = 1.0 / (c * c)
    A = (d[0] * d[0] + d[1] * d[1]) * inv_a2 + d[2] * d[2] * inv_c2
    B = 2.0 * ((q0 * d[0] + q1 * d[1]) * inv_a2 + q2 * d[2] * inv_c2)
    C = (q0 * q0 + q1 * q1) * inv_a2 + q2 * q2 * inv_c2 - 1.0
    disc = B * B - 4.0 * A * C
    hit = disc >= 0.0
    lon = np.full(shape, np.nan, dtype=np.float64)
    lat = np.full(shape, np.nan, dtype=np.float64)
    mu = np.zeros(shape, dtype=np.float64)
    t_hit = np.full(shape, np.nan, dtype=np.float64)
    visible = np.zeros(shape, dtype=bool)
    if np.any(hit):
        inv_2A = 1.0 / max(2.0 * A, 1e-30)
        t_v = (-B[hit] + np.sqrt(disc[hit])) * inv_2A
        xb = q0[hit] + t_v * d[0]
        yb = q1[hit] + t_v * d[1]
        zb = q2[hit] + t_v * d[2]
        nxa = xb * inv_a2
        nya = yb * inv_a2
        nzc = zb * inv_c2
        n_obs_z = r[2, 0] * nxa + r[2, 1] * nya + r[2, 2] * nzc
        ok = np.isfinite(t_v) & (n_obs_z >= -1e-12)
        if np.any(ok):
            nlen = np.sqrt(nxa[ok] ** 2 + nya[ok] ** 2 + nzc[ok] ** 2)
            lon_ok, lat_ok = _lon_lat(xb[ok], yb[ok], zb[ok], a, c)
            mu_ok = np.clip(n_obs_z[ok] / np.maximum(nlen, 1e-30), 0.0, None)
            if ok.all():
                visible[hit] = True
                lon[hit] = lon_ok
                lat[hit] = lat_ok
                mu[hit] = mu_ok
                t_hit[hit] = t_v[ok]
            else:
                idx = tuple(arr[ok] for arr in np.nonzero(hit))
                visible[idx] = True
                lon[idx] = lon_ok
                lat[idx] = lat_ok
                mu[idx] = mu_ok
                t_hit[idx] = t_v[ok]
    return lon, lat, visible, mu, t_hit


def sky_to_body(
    sx,
    sy,
    globe: GlobeParams,
    t_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Intersect the near-side spheroid. Returns lon, lat, visible, emission cosine μ."""
    lon, lat, visible, mu, _t = globe_hit(sx, sy, globe, t_s)
    return lon, lat, visible, mu


def body_to_sky(
    lon,
    lat,
    globe: GlobeParams,
    t_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project body lon/lat to sky. Far-side points are marked not visible."""
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    lon, lat = np.broadcast_arrays(lon, lat)
    shape = lon.shape
    xo = np.full(shape, np.nan, dtype=np.float64)
    yo = np.full(shape, np.nan, dtype=np.float64)
    visible = np.zeros(shape, dtype=bool)
    mu = np.zeros(shape, dtype=np.float64)
    active = np.isfinite(lon) & np.isfinite(lat)
    if not np.any(active):
        return xo, yo, visible, mu
    a = float(globe.equatorial_radius_px)
    c = float(globe.polar_radius_px)
    lv = lon[active]
    bv = lat[active]
    clat = np.cos(bv)
    xb = a * clat * np.cos(lv)
    yb = a * clat * np.sin(lv)
    zb = c * np.sin(bv)
    r = body_to_obs_matrix(globe.pole_pa_rad, globe.sub_obs_lat_rad, globe.sub_obs_lon(t_s))
    xo_v = r[0, 0] * xb + r[0, 1] * yb + r[0, 2] * zb
    yo_v = r[1, 0] * xb + r[1, 1] * yb + r[1, 2] * zb
    inv_a2 = 1.0 / (a * a)
    inv_c2 = 1.0 / (c * c)
    nxa = xb * inv_a2
    nya = yb * inv_a2
    nzc = zb * inv_c2
    n_obs_z = r[2, 0] * nxa + r[2, 1] * nya + r[2, 2] * nzc
    nlen = np.sqrt(nxa * nxa + nya * nya + nzc * nzc)
    mu_v = n_obs_z / np.maximum(nlen, 1e-30)
    vis_v = np.isfinite(xo_v) & (mu_v >= -1e-12)
    xo[active] = xo_v
    yo[active] = yo_v
    visible[active] = vis_v
    mu[active] = np.where(vis_v, np.clip(mu_v, 0.0, None), 0.0)
    return xo, yo, visible, mu


def field_rotate_sky(sx, sy, field_angle_rad: float):
    """Sky-to-detector attitude: inertial sky rotated onto the detector sky axes."""
    return rotate_sky(sx, sy, field_angle_rad)


def render_globe_texture(
    height: int,
    width: int,
    cx: float,
    cy: float,
    field_angle_rad: float,
    globe: GlobeParams,
    t_s: float,
    tex_fn,
    *,
    apply_field: bool = True,
    limb_weight: bool = True,
) -> np.ndarray:
    """Forward V: evaluate a body-fixed texture on the detector at time ``t_s``."""
    from planetrecon.geometry.coords import detector_to_sky, detector_xy_grids

    x, y = detector_xy_grids(height, width)
    sx, sy = detector_to_sky(x, y, cx, cy)
    if apply_field:
        sx, sy = field_rotate_sky(sx, sy, -float(field_angle_rad))
    lon, lat, visible, mu = sky_to_body(sx, sy, globe, t_s)
    img = np.zeros((int(height), int(width)), dtype=np.float64)
    if np.any(visible):
        val = np.asarray(tex_fn(lon[visible], lat[visible]), dtype=np.float64)
        if limb_weight:
            val = val * (0.35 + 0.65 * mu[visible])
        img[visible] = val
    return img
