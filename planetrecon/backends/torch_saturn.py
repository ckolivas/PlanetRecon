"""CUDA Saturn geometry with the CPU model's disjoint-layer support rules."""
import numpy as np
import torch

from planetrecon.backends.torch_globe import TorchGlobeAccumulator, TorchGlobeWarp
from planetrecon.geometry.globe import body_to_obs_matrix
from planetrecon.geometry.rings import EDGE_ON_MU, ring_normal_obs, sun_direction_obs
from planetrecon.geometry.saturn import LAYER_FAR_RING, LAYER_GLOBE, LAYER_NEAR_RING, LAYER_MOON, LIMB_TAPER_MU


class TorchSaturnWarp(TorchGlobeWarp):
    def __init__(self, shape, model, device='cuda:0'):
        super().__init__(shape,model,device)
        g = model.globe
        self.ring_matrix = body_to_obs_matrix(g.pole_pa_rad,g.sub_obs_lat_rad,0.)
        self.normal = ring_normal_obs(g)
        self.sun = sun_direction_obs(g,model.rings)
        self._saturn_constants_cache = {}
        self._last_ring_inside = None

    def classify(self, pose, x=None, y=None, *, mask_moon=True, motion_only=False):
        """Layer labels and regions at one pose, or a batch (leading axis) for a pose sequence.

        ``motion_only`` returns just labels, motion labels and exclusions (no shadows or regions).
        """
        x, y = (self.x,self.y) if x is None else (x,y)
        model, g, rings = self.model, self.model.globe, self.model.rings
        P = self.poses(pose, pose)
        sx, sy = x-P([p.cx for p in P.srcs]), P([p.cy for p in P.srcs])-y
        if model.apply_field:
            sx, sy = self.rotate(sx,sy,P.angles([-p.field_angle_rad for p in P.srcs]))
        times = [p.t_s if model.apply_surface else g.reference_epoch_s for p in P.srcs]
        r = P.matrices([g.sub_obs_lon(t_s) for t_s in times], g)
        ia, ic = 1/g.equatorial_radius_px**2, 1/g.polar_radius_px**2
        q = [P(r[:,0,i])*sx+P(r[:,1,i])*sy for i in range(3)]
        d = [P(r[:,2,i]) for i in range(3)]
        aa = (r[:,2,0]**2+r[:,2,1]**2)*ia+r[:,2,2]**2*ic
        bb = 2*((q[0]*d[0]+q[1]*d[1])*ia+q[2]*d[2]*ic)
        cc = (q[0]**2+q[1]**2)*ia+q[2]**2*ic-1
        disc = bb*bb-4*P(aa)*cc
        tg = torch.where(disc >= 0,(-bb+disc.clamp_min(0).sqrt())/P(np.maximum(2*aa,1e-30)),torch.nan)
        xb,yb,zb = [q[i]+tg*d[i] for i in range(3)]
        nz = d[0]*(xb*ia)+d[1]*(yb*ia)+d[2]*(zb*ic)
        on_globe = (disc >= 0) & torch.isfinite(tg) & (nz >= -1e-12)
        tg = torch.where(on_globe,tg,torch.nan)
        n, rt = self.normal, self.ring_matrix.T
        if model.edge_on:
            tr = torch.full_like(sx,torch.nan)
            on_ring = torch.zeros_like(sx,dtype=torch.bool)
        else:
            tr = -(n[0]*sx+n[1]*sy)/n[2]
            xb = rt[0,0]*sx+rt[0,1]*sy+rt[0,2]*tr
            yb = rt[1,0]*sx+rt[1,1]*sy+rt[1,2]*tr
            radius = torch.hypot(xb,yb)
            on_ring = torch.isfinite(tr) & (radius >= rings.inner_radius_px) & (radius <= rings.outer_radius_px)
            tr = torch.where(on_ring,tr,torch.nan)
        near, far = on_ring & (tr >= 0), on_ring & (tr < 0)
        labels = torch.zeros_like(sx,dtype=torch.int8)
        labels = torch.where(far,LAYER_FAR_RING,labels)
        labels = torch.where(on_globe,LAYER_GLOBE,labels)
        labels = torch.where(near,LAYER_NEAR_RING,labels)

        if not motion_only:
            # A ray from each ring point toward the Sun intersects the oblate globe.
            pb = [rt[i,0]*sx+rt[i,1]*sy+rt[i,2]*tr for i in range(3)]
            db = rt @ self.sun
            aa = (db[0]**2+db[1]**2)*ia+db[2]**2*ic
            bb = 2*((pb[0]*db[0]+pb[1]*db[1])*ia+pb[2]*db[2]*ic)
            cc = (pb[0]**2+pb[1]**2)*ia+pb[2]**2*ic-1
            disc = bb*bb-4*aa*cc
            root = disc.clamp_min(0).sqrt()
            u1,u2 = (-bb-root)/max(2*aa,1e-30),(-bb+root)/max(2*aa,1e-30)
            globe_shadow = on_ring & (disc >= 0) & ((u1 > 1e-4) | (u2 > 1e-4))
            # The reverse shadow test intersects globe-to-Sun rays with the annulus.
            denom = float(n @ self.sun)
            ring_shadow = torch.zeros_like(on_globe)
            if abs(denom) >= EDGE_ON_MU:
                u = -(n[0]*sx+n[1]*sy+n[2]*tg)/denom
                px,py,pz = sx+u*self.sun[0],sy+u*self.sun[1],tg+u*self.sun[2]
                xb = rt[0,0]*px+rt[0,1]*py+rt[0,2]*pz
                yb = rt[1,0]*px+rt[1,1]*py+rt[1,2]*pz
                radius = torch.hypot(xb,yb)
                ring_shadow = on_globe & (u > 1e-4) & (radius >= rings.inner_radius_px) & (radius <= rings.outer_radius_px)

        invalid = torch.zeros_like(on_globe)
        if model.edge_on:
            invalid |= ((n[0]*sx+n[1]*sy).abs() <= rings.outer_radius_px*abs(n[2])+.5) & (torch.hypot(sx,sy) <= rings.outer_radius_px+.5)
        moon = model.moon
        if moon is not None and mask_moon:
            dt = np.array([p.t_s-g.reference_epoch_s for p in P.srcs])
            cx, cy = np.array([p.cx for p in P.srcs]), np.array([p.cy for p in P.srcs])
            mx,my = P(moon.x+moon.vx_px_s*dt-cx),P(cy-moon.y-moon.vy_px_s*dt)
            mx,my = self.rotate(mx,my,-model.field_angle0_rad if model.apply_field else 0.)
            mx,my = self.rotate(mx,my,P.angles([p.field_angle_rad if model.apply_field else 0. for p in P.srcs]))
            moon_mask = torch.hypot(x-(mx+P(cx)),y-(P(cy)-my)) <= moon.radius_px
            labels = torch.where(moon_mask,LAYER_MOON,labels)
            invalid |= moon_mask
        motion_labels = torch.where(on_globe & (labels != LAYER_MOON),LAYER_GLOBE,labels)
        if motion_only:
            return {'labels':labels,'motion_labels':motion_labels,'invalid':invalid}
        regions = torch.zeros_like(labels)
        regions = torch.where(motion_labels == LAYER_GLOBE,torch.where(ring_shadow,3,1),regions)
        regions = torch.where((motion_labels == LAYER_NEAR_RING) | (motion_labels == LAYER_FAR_RING),
                              torch.where(globe_shadow,4,2),regions)
        regions = torch.where(invalid,-1,regions)
        # Preserve quality scoring on exposed globe texture, independently of
        # the added overlap coverage. Ring edges must not inflate frame scores.
        quality_regions = torch.where((labels == LAYER_GLOBE) & ~(on_ring & model.low_opening),regions,-1)
        return {'labels':labels,'motion_labels':motion_labels,'regions':regions,'invalid':invalid,
                'quality_regions':quality_regions}

    def map(self, src, ref, info=None, *, x=None, y=None, gain=False, placement=False):
        # The continuous warp only consumes exclusions, not ring/shadow labels.
        # Classification is still performed for scoring and layer coverage.
        needs_mask = self.model.moon is not None or self.model.edge_on
        mapped_info = ((self.classify(src,x,y,motion_only=True) if x is not None or info is None else info)
                       if needs_mask else None)
        out_x,out_y,valid,*rest = super().map(src,ref,limb_taper=LIMB_TAPER_MU,x=x,y=y,gain=gain,
                                              placement=placement)
        # (spin, moved) of the globe map follow the gain, if any (TorchGlobeWarp.map).
        place = tuple(rest[-2:]) if placement else None
        rest = rest[:-2] if placement else rest
        self._last_ring_inside = None
        if self.fused is not None:
            out_x, out_y, rest, place, ring_in = self.fused_extras(src, ref, out_x, out_y, rest, x, y, place)
            self._last_ring_inside = ring_in
        else:
            out_x, out_y, rest, place, ring_in = self.front_ring(src, ref, out_x, out_y, rest, x, y, place)
            self._last_ring_inside = ring_in
        if place is not None and len(place) == 2:  # No near ring applied: nothing held beside it.
            place = (*place, torch.zeros_like(place[0]))
        rest = [*rest, *place] if placement else rest
        if mapped_info is not None:
            valid &= ~mapped_info['invalid']
        if info is not None and needs_mask:
            valid &= ~info['invalid']
        if self.fused is None and self.model.ring_motion:
            out_x, out_y = self.ring_motion(src, ref, out_x, out_y, x, y)
        return (out_x,out_y,valid,*rest)

    def fused_extras(self, src, ref, out_x, out_y, rest, x=None, y=None, place=None):
        """``front_ring`` then ``ring_motion`` as one kernel with one table of per-pose values."""
        from planetrecon.backends import triton_warp as K
        from planetrecon.geometry.saturn import (RING_FRONT_EDGE_PX, RING_FRONT_INSIDE_PX, RING_MOTION_CLEAR_PX,
                                                 RING_MOTION_EDGE_PX, RING_MOTION_FADE_PER_SHIFT)
        from planetrecon.geometry.limb import PLACEMENT_PX
        model, g = self.model, self.model.globe
        P = self.poses(src, ref)
        moving = [model.apply_surface and g.surface_rate_rad_s*(s.t_s-r.t_s) != 0 for s, r in zip(P.srcs, P.refs)]
        front = not model.edge_on and any(moving)
        turns = [model.ring_turn(s.t_s, r.t_s) if m and model.ring_motion else np.eye(2)
                 for m, s, r in zip(moving, P.srcs, P.refs)]
        motion = model.ring_motion and any(not np.array_equal(m, np.eye(2)) for m in turns)
        if not (front or motion):
            return out_x, out_y, rest, place, None
        field = model.apply_field
        params = np.zeros((len(P), 15))
        for row, s, r, m in zip(params, P.srcs, P.refs, turns):
            delta = r.field_angle_rad-s.field_angle_rad if field else 0.
            row[:10] = (s.cx, s.cy, np.cos(-s.field_angle_rad), np.sin(-s.field_angle_rad), np.cos(delta),
                        np.sin(delta), r.cx, r.cy, np.cos(r.field_angle_rad), np.sin(r.field_angle_rad))
            row[10] = model.ring_turn_chord(s.t_s, r.t_s) if motion else 0.
            row[11:15] = (m[0, 0]-1., m[0, 1], m[1, 0], m[1, 1]-1.)
        clearance = model.ring_clearance if motion else []
        ckey = len(clearance)
        constants_t = self._saturn_constants_cache.get(ckey)
        if constants_t is None:
            rt, plane = model.ring_body, model.ring_plane  # Not edge-on: front or motion applies.
            constants = [*rt[0], *rt[1], *plane, model.rings.inner_radius_px, model.rings.outer_radius_px,
                         model.ring_foreshortening, g.equatorial_radius_px]
            for k in range(2):
                v, sunward = clearance[k] if k < len(clearance) else ((0., 0.), False)
                constants += [float(v[0]), float(v[1]), float(sunward)]
            constants += [*RING_FRONT_EDGE_PX, *RING_MOTION_EDGE_PX, *RING_MOTION_CLEAR_PX, RING_MOTION_FADE_PER_SHIFT,
                          RING_FRONT_INSIDE_PX, *PLACEMENT_PX]
            constants_t = torch.tensor(constants, device=self.device, dtype=torch.float64)
            self._saturn_constants_cache[ckey] = constants_t
        params_t = torch.as_tensor(params.reshape(-1), device=self.device)
        single = out_x.ndim == 2
        lead = (lambda a: a[None]) if single else (lambda a: a)
        gain = rest[0] if rest else None
        new_x, new_y, new_gain, new_place, new_ring = K.saturn_extras(
            params_t, constants_t, lead(out_x), lead(out_y),
            None if gain is None else lead(gain), x=None if x is None else lead(x), y=None if y is None else lead(y),
            field=field, front=front, motion=motion, clearance=len(clearance),
            placement=None if place is None else tuple(lead(a) for a in place))
        if single:
            new_x, new_y = new_x[0], new_y[0]
            new_gain = None if new_gain is None else new_gain[0]
            new_place = None if new_place is None else tuple(a[0] for a in new_place)
            new_ring = None if new_ring is None else new_ring[0]
        return new_x, new_y, ([new_gain] if gain is not None else rest), new_place, new_ring

    def front_ring(self, src, ref, out_x, out_y, rest, x=None, y=None, place=None):
        """Return the near ring in front of the globe to field alignment (SaturnSceneModel.src_to_ref).

        ``place`` is the globe map's (spin, moved) pair, or None: the ring alignment keeps
        ``keep`` of the applied part and holds the rest, and ring light inside the near ring's
        edges is not globe light. Returns (spin, kept, held) and ring_inside.
        """
        model, g = self.model, self.model.globe
        P = self.poses(src, ref)
        if model.edge_on or not model.apply_surface or all(
                g.surface_rate_rad_s*(s.t_s-r.t_s) == 0 for s, r in zip(P.srcs, P.refs)):
            return out_x, out_y, rest, place, None
        x, y = (self.x,self.y) if x is None else (x,y)
        sx, sy = x-P([p.cx for p in P.srcs]), P([p.cy for p in P.srcs])-y
        angle = P.angles([r.field_angle_rad-s.field_angle_rad if model.apply_field else 0.
                          for s, r in zip(P.srcs, P.refs)])
        fx, fy = self.rotate(sx, sy, angle)
        fx, fy = fx+P([r.cx for r in P.refs]), P([r.cy for r in P.refs])-fy
        if model.apply_field:
            sx, sy = self.rotate(sx, sy, P.angles([-p.field_angle_rad for p in P.srcs]))
        coords = model._ring_plane_coords(sx, sy)
        dsx, dsy = out_x-fx, fy-out_y
        if model.apply_field:
            dsx, dsy = self.rotate(dsx, dsy, P.angles([-r.field_angle_rad for r in P.refs]))
        keep = 1.-model.front_ring_hold(sx, sy, dsx, dsy, _coords=coords)
        ring_in = model.front_ring_inside(sx, sy, _coords=coords)
        globe = 1.-ring_in
        rest = [1.+globe*keep*(gain-1.) for gain in rest]
        if place is not None:
            place = (globe*place[0], globe*keep*place[1], globe*(1.-keep)*place[1])
        return fx+keep*(out_x-fx), fy+keep*(out_y-fy), rest, place, ring_in if place is not None else None

    def ring_motion(self, src, ref, out_x, out_y, x=None, y=None):
        """Add the rings' turn with the planet (SaturnSceneModel.src_to_ref) to mapped coordinates."""
        model, g = self.model, self.model.globe
        P = self.poses(src, ref)
        turns = [np.eye(2) if g.surface_rate_rad_s*(s.t_s-r.t_s) == 0 or not model.apply_surface
                 else model.ring_turn(s.t_s, r.t_s) for s, r in zip(P.srcs, P.refs)]
        if all(np.array_equal(m, np.eye(2)) for m in turns):
            return out_x, out_y
        m = np.stack(turns)
        x, y = (self.x,self.y) if x is None else (x,y)
        sx, sy = x-P([p.cx for p in P.srcs]), P([p.cy for p in P.srcs])-y
        if model.apply_field:
            sx, sy = self.rotate(sx, sy, P.angles([-p.field_angle_rad for p in P.srcs]))
        weight = model.ring_motion_weight(sx, sy, P([model.ring_turn_chord(s.t_s, r.t_s) for s, r in zip(P.srcs, P.refs)]))
        # Turned minus unturned field-free offsets, then the reference field attitude.
        rx = P(m[:,0,0]-1.)*sx+P(m[:,0,1])*sy
        ry = P(m[:,1,0])*sx+P(m[:,1,1]-1.)*sy
        if model.apply_field:
            rx, ry = self.rotate(rx, ry, P.angles([r.field_angle_rad for r in P.refs]))
        return out_x+weight*rx, out_y-weight*ry


class TorchSaturnAccumulator(TorchGlobeAccumulator, TorchSaturnWarp):
    """Reuse colour scatter sums with continuous Saturn motion mapping.

    The accumulator's cooperative initializer creates the Saturn warp, then
    allocates resident sums. Only scoring's region mask returns to the CPU.
    """
    def __init__(self, shape, model, color, accum, weight, demosaic_accum, demosaic_weight,
                 globe_weight, ring_weight, ref, device='cuda:0', grid=None):
        super().__init__(shape,model,color,accum,weight,demosaic_accum,demosaic_weight,device,grid)
        self.globe_weight,self.ring_weight = self.tensor(globe_weight),self.tensor(ring_weight)
        self.prepared_pose,self.source_info = None,None

    def prepare_source(self, pose):
        self.source_info = self.classify(pose)
        self.prepared_pose = pose
        return self.source_info['quality_regions'].cpu().numpy()

    def sample_map(self, pose, ref, sample_xy=None, gain=False, placement=False):
        if self.prepared_pose != pose:
            # Scoring regions only return to the host when prepare_source is asked.
            self.source_info, self.prepared_pose = self.classify(pose, motion_only=True), pose
        coords = {} if sample_xy is None else {'x':self.tensor(sample_xy[0]),'y':self.tensor(sample_xy[1])}
        return self.map(pose,ref,self.source_info,gain=gain,placement=placement,**coords)

    def placed_sample_map(self, pose, ref, sample_xy=None):
        """``TorchGlobeAccumulator.placed_sample_map``, keeping the near ring over the globe whole."""
        from planetrecon.geometry.limb import placement_share
        *mapped, spin, moved, held = self.sample_map(pose, ref, sample_xy, gain=True, placement=True)
        ring = self._last_ring_inside
        return (*mapped, placement_share(spin - moved, ring if torch.is_tensor(ring) else None, held))

    def layer_labels(self):
        return (self.source_info['motion_labels'], (LAYER_GLOBE, LAYER_NEAR_RING, LAYER_FAR_RING),
                (self.globe_weight.view(-1), self.ring_weight.view(-1)))

    def add_layer_coverage(self, index, weighted):
        labels = self.source_info['motion_labels'].flatten()
        self.globe_weight.flatten().scatter_add_(0,index,weighted*(labels == LAYER_GLOBE))
        self.ring_weight.flatten().scatter_add_(0,index,weighted*((labels == LAYER_NEAR_RING)|(labels == LAYER_FAR_RING)))

    def download(self):
        return (*super().download(), self._detach(self.globe_weight), self._detach(self.ring_weight))
