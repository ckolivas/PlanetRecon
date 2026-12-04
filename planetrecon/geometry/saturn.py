"""Saturn layered scene: globe, near/far rings, moons and illumination masks."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from planetrecon.geometry.coords import detector_to_sky, detector_xy_grids, sky_to_detector
from planetrecon.geometry.fit import fit_disc_ellipse
from planetrecon.geometry.globe import (GlobeParams, body_to_obs_matrix, body_to_sky, field_rotate_sky, globe_hit,
                                        render_globe_texture)
from planetrecon.geometry.limb import LIMB_TAPER_MU, PLACEMENT_PX, ld_ratio
from planetrecon.geometry.model import FieldOnlyModel, OblateGlobeModel, SceneModel
from planetrecon.geometry.pose import FramePose
from planetrecon.geometry.rings import (
    EDGE_ON_MU,
    RingParams,
    globe_shadow_on_ring,
    intersect_ring,
    ring_normal_obs,
    ring_shadow_on_globe,
    ring_transmission,
    sun_direction_obs,
)


LAYER_BACKGROUND = 0
LAYER_FAR_RING = 1
LAYER_GLOBE = 2
LAYER_NEAR_RING = 3
LAYER_MOON = 4
# Ring material, and the spokes on it, turn with Saturn's rotation (spokes were
# measured to follow it within 1%). Light fixed to the viewing or lighting
# geometry does not move: the globe's silhouette across the rings and its shadow
# on them. Ring motion fades in between these distances (px) from them, and out
# between these distances beyond the inner and outer ring edges (blurred ring light).
RING_MOTION_CLEAR_PX = (4.0, 14.0)
RING_MOTION_EDGE_PX = (4.0, 12.0)
# The clearance fade turns tangential ring motion into compression across it
# (at most 1.5 x shift / fade length, smoothstep's steepest slope). Lengthen the
# fade to this many times the frame's in-plane shift so a frame several minutes
# from the output epoch cannot fold the rings into a seam at the globe's limb.
RING_MOTION_FADE_PER_SHIFT = 6.0
# Where the near ring crosses the globe the light is mostly ring, whose
# axisymmetric structure does not move with the globe's spin; it keeps ring
# (field) alignment. Globe spin fades back in between these sky distances (px)
# beyond the ring's edges, so the ring edges' blurred light stays with the ring.
RING_FRONT_EDGE_PX = (1.0, 4.0)
# Inside the near ring's edges over the globe the light is mostly ring, which ring
# alignment places correctly; its share of the globe's misplacement (limb.placement_weight)
# fades out over this many sky px inside the edges.
RING_FRONT_INSIDE_PX = 2.0


def _smoothstep(u):
    u = u.clip(0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


@dataclass(frozen=True)
class MoonTrack:
    x: float
    y: float
    radius_px: float
    vx_px_s: float = 0.0
    vy_px_s: float = 0.0

    def __post_init__(self) -> None:
        for name in ("x", "y", "radius_px", "vx_px_s", "vy_px_s"):
            if not np.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.radius_px <= 0:
            raise ValueError("moon radius must be positive")


def moon_mask(
    x, y, pose: FramePose, moon: MoonTrack, t_ref: float, field_ref_rad: float = 0.0
) -> np.ndarray:
    """Track in reference detector axes: +x right, +y down; rotate with field attitude."""
    dt = float(pose.t_s) - float(t_ref)
    sx0, sy0 = detector_to_sky(
        moon.x + moon.vx_px_s * dt, moon.y + moon.vy_px_s * dt, pose.cx, pose.cy
    )
    sx0, sy0 = field_rotate_sky(sx0, sy0, -float(field_ref_rad))
    rx, ry = field_rotate_sky(sx0, sy0, pose.field_angle_rad)
    mx, my = sky_to_detector(rx, ry, pose.cx, pose.cy)
    return np.hypot(np.asarray(x) - mx, np.asarray(y) - my) <= moon.radius_px


def classify_layers(
    sx,
    sy,
    globe: GlobeParams,
    rings: RingParams,
    t_s: float,
) -> dict:
    lon, lat, on_globe, mu, t_globe = globe_hit(sx, sy, globe, t_s)
    radius, az, t_ring, on_ring, edge_on = intersect_ring(sx, sy, globe, rings)
    # Front/back halves are defined by observer depth, including exposed ansae.
    near = on_ring & (t_ring >= 0.0)
    far = on_ring & (t_ring < 0.0)
    n = ring_normal_obs(globe)
    # At small opening the plane intersection is unavailable. Mask the entire
    # projected band (including its overlap with the globe), with a pixel margin.
    projected_band = (np.abs(n[0] * sx + n[1] * sy)
                      <= rings.outer_radius_px * abs(n[2]) + 0.5)
    projected_band &= np.hypot(sx, sy) <= rings.outer_radius_px + 0.5
    labels = np.full(np.asarray(sx).shape, LAYER_BACKGROUND, dtype=np.int8)
    labels = np.where(far, LAYER_FAR_RING, labels)
    labels = np.where(on_globe, LAYER_GLOBE, labels)
    labels = np.where(near, LAYER_NEAR_RING, labels)
    return {
        "labels": labels,
        "lon": lon,
        "lat": lat,
        "mu": mu,
        "t_globe": t_globe,
        "t_ring": t_ring,
        "ring_radius": radius,
        "ring_azimuth": az,
        "on_globe": on_globe,
        "on_ring": on_ring,
        "near_ring": near,
        "far_ring": far,
        "edge_on": edge_on,
        "ring_degenerate": projected_band if edge_on else np.zeros_like(on_ring),
        "globe_shadow": globe_shadow_on_ring(sx, sy, t_ring, on_ring, globe, rings),
        "ring_shadow": ring_shadow_on_globe(sx, sy, t_globe, on_globe, globe, rings),
    }


class SaturnSceneModel(SceneModel):
    """Globe spin with limb-darkening compensation, rings turning with the planet,
    field attitude on the composite, moons masked."""

    def __init__(
        self,
        globe: GlobeParams,
        rings: RingParams,
        *,
        moon: MoonTrack | None = None,
        apply_field: bool = True,
        apply_surface: bool = True,
        field_angle0_rad: float = 0.0,
        ld_power: float = 0.0,
        ring_motion: bool = True,
    ):
        if rings.inner_radius_px <= globe.equatorial_radius_px:
            raise ValueError("ring inner radius must lie outside the equatorial globe")
        self.globe = globe
        self.rings = rings
        self.moon = moon
        self.apply_field = bool(apply_field)
        self.apply_surface = bool(apply_surface)
        self.field_angle0_rad = float(field_angle0_rad)
        self.ld_power = float(ld_power)
        self.globe_model = OblateGlobeModel(globe, apply_field=apply_field, apply_surface=apply_surface,
                                            ld_power=ld_power)
        self.field_model = FieldOnlyModel()
        n = ring_normal_obs(globe)
        n_z = abs(float(n[2]))
        self.edge_on = n_z < EDGE_ON_MU
        self.low_opening = (not self.edge_on) and n_z < 0.2
        self.transmission = 0.0 if self.edge_on else ring_transmission(globe, rings)
        self.ring_motion = bool(ring_motion) and not self.edge_on
        if not self.edge_on:
            # Observer depth of the ring plane at sky (x, y): z = plane[0] x + plane[1] y.
            self.ring_plane = (-float(n[0] / n[2]), -float(n[1] / n[2]))
            self.ring_body = body_to_obs_matrix(globe.pole_pa_rad, globe.sub_obs_lat_rad, 0.0).T
            # Sky length of a unit ring radius where the near ring crosses the disc.
            self.ring_foreshortening = n_z
        if self.ring_motion:
            # Directions whose rays from a ring point must clear the globe for the
            # point's light to move: toward the observer and (if set) toward the Sun.
            # Body axes with z stretched by a/c, where the globe is a sphere of radius a.
            stretch = np.array([1.0, 1.0, globe.equatorial_radius_px / globe.polar_radius_px])
            def body_direction(obs):
                v = self.ring_body @ np.asarray(obs, dtype=np.float64) * stretch
                return v / np.linalg.norm(v)
            self.ring_clearance = [(body_direction([0.0, 0.0, 1.0]), False)]
            if rings.sun_lon_rad is not None or rings.sun_lat_rad is not None:
                self.ring_clearance.append((body_direction(sun_direction_obs(globe, rings)), True))

    def _ring_plane_coords(self, sx, sy):
        rt, (px, py) = self.ring_body, self.ring_plane
        z = px * sx + py * sy
        xb = rt[0, 0] * sx + rt[0, 1] * sy + rt[0, 2] * z
        yb = rt[1, 0] * sx + rt[1, 1] * sy + rt[1, 2] * z
        r2 = xb * xb + yb * yb
        return z, xb, yb, r2, r2 ** 0.5

    def ring_motion_weight(self, sx, sy, chord=0.0, *, _coords=None):
        """Share of ring motion (0..1) at field-free sky offsets from the centre; numpy or torch.

        ``chord`` (ring_turn_chord) is the frame's in-plane shift per unit ring radius;
        it lengthens the clearance fade. Scalar, or per pose broadcastable against sx.
        """
        _z, xb, yb, r2, r = self._ring_plane_coords(sx, sy) if _coords is None else _coords
        lo, hi = RING_MOTION_EDGE_PX
        weight = (_smoothstep((r - (self.rings.inner_radius_px - hi)) / (hi - lo))
                  * _smoothstep((self.rings.outer_radius_px + hi - r) / (hi - lo)))
        lo, hi = RING_MOTION_CLEAR_PX
        span = (RING_MOTION_FADE_PER_SHIFT * chord * r).clip(hi - lo, None)
        for v, sunward in self.ring_clearance:
            along = xb * v[0] + yb * v[1]
            clear = (r2 - along * along).clip(0.0, None) ** 0.5 - self.globe.equatorial_radius_px
            if sunward:
                # Only points beyond the globe from the Sun can be in its shadow.
                clear = clear + (along >= 0) * 1e9
            weight = weight * _smoothstep((clear - lo) / span)
        return weight

    def front_ring_cover(self, sx, sy, *, _coords=None):
        """Share (0..1) of ring alignment at field-free sky offsets where the near ring crosses
        the globe (1 on the ring, fading beyond its edges); numpy or torch. Zero for edge-on rings."""
        if self.edge_on:
            return 0.0 * sx
        z, _xb, _yb, _r2, r = self._ring_plane_coords(sx, sy) if _coords is None else _coords
        beyond = ((self.rings.inner_radius_px - r).clip(0.0, None)
                  + (r - self.rings.outer_radius_px).clip(0.0, None)) * self.ring_foreshortening
        lo, hi = RING_FRONT_EDGE_PX
        # Only the near half lies in front of the disc; the far half is hidden behind it.
        return (1.0 - _smoothstep((beyond - lo) / (hi - lo))) * (z >= 0)

    def front_ring_hold(self, sx, sy, dsx, dsy, *, _coords=None):
        """``front_ring_cover`` where moving by the field-free sky offset (dsx, dsy) would carry ring
        light across the ring's edges by PLACEMENT_PX (smoothstep between them); numpy or torch.
        At low openings spin runs along the near ring, so the globe's alignment serves both."""
        if self.edge_on:
            return 0.0 * sx
        coords = self._ring_plane_coords(sx, sy) if _coords is None else _coords
        _z, xb, yb, _r2, r = coords
        rt, (px, py) = self.ring_body, self.ring_plane
        dxb = (rt[0, 0] + rt[0, 2] * px) * dsx + (rt[0, 1] + rt[0, 2] * py) * dsy
        dyb = (rt[1, 0] + rt[1, 2] * px) * dsx + (rt[1, 1] + rt[1, 2] * py) * dsy
        cross = abs(xb * dxb + yb * dyb) / r.clip(1.0, None) * self.ring_foreshortening
        lo, hi = PLACEMENT_PX
        return self.front_ring_cover(sx, sy, _coords=coords) * _smoothstep((cross - lo) / (hi - lo))

    def front_ring_inside(self, sx, sy, *, _coords=None):
        """Share (0..1) of ring light where the near ring crosses the globe: 1 from
        RING_FRONT_INSIDE_PX inside its edges, 0 outside them; numpy or torch. Zero for edge-on rings."""
        if self.edge_on:
            return 0.0 * sx
        z, _xb, _yb, _r2, r = self._ring_plane_coords(sx, sy) if _coords is None else _coords
        inside, outside = r - self.rings.inner_radius_px, self.rings.outer_radius_px - r
        depth = (inside - (inside - outside).clip(0.0, None)) * self.ring_foreshortening  # The nearer edge.
        return _smoothstep(depth / RING_FRONT_INSIDE_PX) * (z >= 0)

    def ring_light(self, x, y, pose: FramePose):
        """``front_ring_inside`` at detector pixel centres seen at ``pose`` (numpy)."""
        sx, sy = detector_to_sky(x, y, pose.cx, pose.cy)
        if self.apply_field:
            sx, sy = field_rotate_sky(sx, sy, -pose.field_angle_rad)
        return self.front_ring_inside(sx, sy)

    def ring_turn_chord(self, t_src: float, t_ref: float) -> float:
        """In-plane distance a ring point moves between the two times, per unit ring radius."""
        g = self.globe
        return 2.0 * abs(np.sin(0.5 * (g.sub_obs_lon(t_src) - g.sub_obs_lon(t_ref))))

    def ring_turn(self, t_src: float, t_ref: float) -> np.ndarray:
        """2x2 map of field-free sky offsets on the ring plane from t_src to t_ref (rings turn with the globe)."""
        g = self.globe
        rs = body_to_obs_matrix(g.pole_pa_rad, g.sub_obs_lat_rad, g.sub_obs_lon(t_src))
        rr = body_to_obs_matrix(g.pole_pa_rad, g.sub_obs_lat_rad, g.sub_obs_lon(t_ref))
        on_plane = np.array([[1.0, 0.0], [0.0, 1.0], list(self.ring_plane)])
        return (rr @ rs.T @ on_plane)[:2]

    def classify_detector(self, x, y, pose: FramePose, *, mask_moon: bool = True) -> dict:
        sx, sy = detector_to_sky(x, y, pose.cx, pose.cy)
        if self.apply_field:
            sx, sy = field_rotate_sky(sx, sy, -pose.field_angle_rad)
        t = pose.t_s if self.apply_surface else self.globe.reference_epoch_s
        info = classify_layers(sx, sy, self.globe, self.rings, t)
        if self.moon is not None and mask_moon:
            moon_pose = pose if self.apply_field else replace(pose, field_angle_rad=0.0)
            moon = moon_mask(
                x, y, moon_pose, self.moon, self.globe.reference_epoch_s,
                self.field_angle0_rad if self.apply_field else 0.0
            )
            info["labels"] = np.where(moon, LAYER_MOON, info["labels"])
            info["moon"] = moon
        else:
            info["moon"] = np.zeros(np.asarray(x).shape, dtype=bool)
        return info

    def reconstruction_labels(self, info: dict) -> np.ndarray:
        """Assign observed ring/globe composites to the globe layer inside the disc.

        Physical front/back labels remain available for rendering. Stacking
        retains the measured composite brightness without attempting to unmix
        or subtract the foreground ring. Moon and edge-on exclusions still apply.
        """
        return np.where(info["on_globe"] & ~info["moon"], LAYER_GLOBE, info["labels"])

    def reconstruction_regions(self, info: dict) -> np.ndarray:
        """Motion/illumination regions for a single-image backprojection.

        Codes 1/3 are lit/shadowed globe, 2/4 are lit/shadowed rings, 0 is
        background. -1 is unsupported. Foreground ring/globe composites use
        the globe warp as an approximation, retaining their observed intensity.
        """
        labels = self.reconstruction_labels(info)
        globe = labels == LAYER_GLOBE
        ring = (labels == LAYER_NEAR_RING) | (labels == LAYER_FAR_RING)
        region = np.zeros(labels.shape, dtype=np.int8)
        region = np.where(globe, np.where(info["ring_shadow"], 3, 1), region)
        region = np.where(ring, np.where(info["globe_shadow"], 4, 2), region)
        invalid = info["moon"] | info["ring_degenerate"]
        return np.where(invalid, -1, region)

    def src_to_ref(self, x, y, src: FramePose, ref: FramePose, gain: bool = False, placement: bool = False):
        """With ``placement`` (and ``gain``) a fifth and sixth array: px each globe sample is kept off
        its spin position by the limb taper and the near ring's alignment, and the part of that the
        ring alignment holds beside the ring (``limb.placement_weight``)."""
        from planetrecon.geometry.limb import limb_blend
        sx0, sy0 = detector_to_sky(x, y, src.cx, src.cy)
        if self.apply_field:
            sx, sy = field_rotate_sky(sx0, sy0, -src.field_angle_rad)
            frx, fry = field_rotate_sky(sx0, sy0, ref.field_angle_rad - src.field_angle_rad)
        else:
            sx, sy = sx0, sy0
            frx, fry = sx0, sy0
        fx, fy = sky_to_detector(frx, fry, ref.cx, ref.cy)
        fv = np.isfinite(fx) & np.isfinite(fy)
        info = self.classify_detector(x, y, src) if self.moon is not None or self.edge_on else None
        valid = fv if info is None else fv & ~info['moon'] & ~info['ring_degenerate']
        if not self.apply_surface or self.globe.surface_rate_rad_s*(src.t_s-ref.t_s) == 0:
            if placement:
                return fx, fy, valid, np.ones(np.shape(fx)), np.zeros(np.shape(fx)), np.zeros(np.shape(fx))
            return (fx, fy, valid, np.ones(np.shape(fx))) if gain else (fx, fy, valid)
        if info is None:
            # Ring and illumination classification is unnecessary for the
            # smooth globe warp. Keep the same ray intersection and visibility.
            lon, lat, on_globe, mu, _ = globe_hit(sx, sy, self.globe, src.t_s)
            info = dict(lon=lon, lat=lat, on_globe=on_globe, mu=mu)
        gx, gy, visible, mu_ref = body_to_sky(info['lon'], info['lat'], self.globe, ref.t_s)
        if self.apply_field:
            gx, gy = field_rotate_sky(gx, gy, ref.field_angle_rad)
        gx, gy = sky_to_detector(gx, gy, ref.cx, ref.cy)
        # Telescope blur crosses silhouettes and shadows. They are not walls
        # between independent measurements. Taper only the differential spin
        # displacement at BOTH visible limbs; retain ordinary field alignment
        # wherever surface correspondence is uncertain or newly visible.
        use = info['on_globe'] & visible
        blend = limb_blend(info['mu'], mu_ref, use, LIMB_TAPER_MU)
        dx = fx + blend*np.where(blend > 0, gx-fx, 0.)
        dy = fy + blend*np.where(blend > 0, gy-fy, 0.)
        coords = None if self.edge_on else self._ring_plane_coords(sx, sy)
        # The near ring in front of the globe keeps ring alignment where spin would move it across its edges.
        dsx, dsy = dx - fx, fy - dy
        if self.apply_field:
            dsx, dsy = field_rotate_sky(dsx, dsy, -ref.field_angle_rad)
        keep = 1. - self.front_ring_hold(sx, sy, dsx, dsy, _coords=coords)
        ring_in = self.front_ring_inside(sx, sy, _coords=coords)
        dx, dy = fx + keep*(dx - fx), fy + keep*(dy - fy)
        if self.ring_motion:
            # Ring points turn about the pole; zero weight on and near the globe.
            weight = self.ring_motion_weight(sx, sy, self.ring_turn_chord(src.t_s, ref.t_s), _coords=coords)
            m = self.ring_turn(src.t_s, ref.t_s)
            rx, ry = m[0, 0]*sx + m[0, 1]*sy, m[1, 0]*sx + m[1, 1]*sy
            if self.apply_field:
                rx, ry = field_rotate_sky(rx, ry, ref.field_angle_rad)
            rx, ry = sky_to_detector(rx, ry, ref.cx, ref.cy)
            dx = dx + weight*(rx - fx)
            dy = dy + weight*(ry - fy)
        if not gain:
            return dx, dy, valid
        if not self.ld_power:
            scale = np.ones(np.shape(dx))
        else:
            ratio = ld_ratio(np.asarray(mu_ref, dtype=np.float64), np.asarray(info['mu'], dtype=np.float64),
                             self.ld_power)
            scale = 1. + (1. - ring_in)*keep*(blend*np.where(blend > 0, ratio - 1., 0.))
        if not placement:
            return dx, dy, valid, scale
        # Globe light deposited at fx + keep*blend*(g - f) belongs at g.
        spin = np.where(use, np.hypot(gx - fx, gy - fy), 0.) * (1. - ring_in)
        return dx, dy, valid, scale, (1. - keep*blend) * spin, (1. - keep) * blend * spin


def fit_saturn_geometry(image: np.ndarray) -> dict:
    """Globe from the inner disc; rings from the outer bright annulus. Ansae do not set the globe radius."""
    from planetrecon.geometry.fit import as_luma_plane
    base = fit_disc_ellipse(image)
    if not base["ok"]:
        return {**base, "opening_rad": 0.0, "ring_inner": None, "ring_outer": None}
    img = as_luma_plane(image)
    finite_mask = np.isfinite(img)
    sky, peak = (float(v) for v in np.percentile(img[finite_mask], (10, 99)))
    mask = finite_mask & (img > sky + 0.25 * (peak - sky))
    yy, xx = np.indices(img.shape, dtype=np.float64)
    cx, cy = float(base["cx"]), float(base["cy"])
    rr = np.hypot(xx + 0.5 - cx, yy + 0.5 - cy)
    r_bright = rr[mask]
    if r_bright.size < 9:
        return {**base, "opening_rad": 0.0, "ring_inner": None, "ring_outer": None}
    r95 = float(np.percentile(r_bright, 95))
    core = mask & (rr < 0.5 * r95)
    if int(core.sum()) < 9:
        core = mask & (rr < 0.7 * r95)
    globe = fit_disc_ellipse(np.where(core, img, sky))
    if globe["ok"]:
        out = dict(globe)
    else:
        out = dict(base)
    band = mask & (rr > 0.65 * r95)
    degeneracy = list(out.get("degeneracy") or ())
    opening = 0.0
    inner = None
    outer = None
    if int(band.sum()) >= 20:
        ring = fit_disc_ellipse(np.where(band, img, sky))
        if ring["ok"] and ring["semi_major"] > 1e-6:
            ratio = float(np.clip(ring["semi_minor"] / ring["semi_major"], 0.0, 1.0))
            opening = float(np.arcsin(ratio))
            inner = float(out["radius"]) * 1.12
            outer = float(ring["semi_major"])
            if ratio < EDGE_ON_MU:
                degeneracy.append("edge_on_rings")
            elif ratio < 0.2:
                degeneracy.append("low_opening")
    out["degeneracy"] = tuple(dict.fromkeys(degeneracy))
    out["opening_rad"] = opening
    out["ring_inner"] = inner
    out["ring_outer"] = outer
    out["outer_bright_radius"] = r95
    return out


def default_ring_profile(radius, azimuth, inner: float, outer: float):
    x = (np.asarray(radius, dtype=np.float64) - inner) / max(outer - inner, 1e-6)
    return 0.25 + 0.85 * np.exp(-((x - 0.35) / 0.22) ** 2)


def render_saturn(
    height: int,
    width: int,
    pose: FramePose,
    globe: GlobeParams,
    rings: RingParams,
    globe_tex,
    *,
    ring_tex=None,
    moon: MoonTrack | None = None,
    apply_field: bool = True,
    field_angle0_rad: float = 0.0,
    turning_rings: bool = False,
) -> np.ndarray:
    """Composite far ring, globe, near ring.

    Ring texture is fixed to the viewing geometry (as the A ring's azimuthal
    brightness asymmetry is), or with ``turning_rings`` fixed to ring material
    turning with the globe (as spokes are).
    """
    x, y = detector_xy_grids(height, width)
    sx, sy = detector_to_sky(x, y, pose.cx, pose.cy)
    if apply_field:
        sx, sy = field_rotate_sky(sx, sy, -float(pose.field_angle_rad))
    info = classify_layers(sx, sy, globe, rings, pose.t_s)
    img = np.zeros((int(height), int(width)), dtype=np.float64)
    tex = ring_tex if ring_tex is not None else (
        lambda radius, azimuth: default_ring_profile(radius, azimuth, rings.inner_radius_px, rings.outer_radius_px)
    )
    # Azimuth fixed to the turning body: the observer-fixed azimuth plus the sub-observer longitude.
    turn = globe.sub_obs_lon(pose.t_s) if turning_rings else 0.0
    tex_r = lambda radius, azimuth: tex(radius, azimuth + turn)
    trans = 0.0 if info["edge_on"] else ring_transmission(globe, rings)
    if np.any(info["far_ring"]):
        val = np.asarray(
            tex_r(info["ring_radius"][info["far_ring"]], info["ring_azimuth"][info["far_ring"]]),
            dtype=np.float64,
        )
        val = np.where(info["globe_shadow"][info["far_ring"]], 0.05 * val, val)
        img[info["far_ring"]] = val
    globe_img = render_globe_texture(
        height, width, pose.cx, pose.cy, pose.field_angle_rad, globe, pose.t_s, globe_tex,
        apply_field=apply_field, limb_weight=True,
    )
    if np.any(info["ring_shadow"]):
        globe_img = globe_img.copy()
        globe_img[info["ring_shadow"]] *= 0.15
    img = np.where(info["on_globe"], globe_img, img)
    if np.any(info["near_ring"]):
        near_vals = np.zeros_like(img)
        val = np.asarray(
            tex_r(info["ring_radius"][info["near_ring"]], info["ring_azimuth"][info["near_ring"]]),
            dtype=np.float64,
        )
        val = np.where(info["globe_shadow"][info["near_ring"]], 0.05 * val, val)
        near_vals[info["near_ring"]] = val
        overlap = info["near_ring"] & info["on_globe"]
        near_only = info["near_ring"] & ~info["on_globe"]
        img = np.where(near_only, near_vals, img)
        img = np.where(overlap, near_vals + trans * img, img)
    if moon is not None:
        moon_pose = pose if apply_field else replace(pose, field_angle_rad=0.0)
        m = moon_mask(x, y, moon_pose, moon, globe.reference_epoch_s,
                      field_angle0_rad if apply_field else 0.0)
        img = np.where(m, 1.35, img)
    return img
