"""Float64 CUDA globe projection and resident measurement accumulation.

Uses the CPU operator's pixel centres, visibility and near-integer snapping.
Only small attitude matrices are computed on the host. No capture-sized cache
or interpolated-frame stack is retained; memory is bounded by detector size.

Poses may be a single ``FramePose`` or a sequence of them (a batch). Batched
calls compute the same per-pose host scalars and return a leading batch axis,
so several frames share each kernel launch.
"""
import numpy as np
import torch

from planetrecon.detector import cfa_labels, is_bayer
from planetrecon.geometry.globe import body_to_obs_matrix
from planetrecon.geometry.pose import FramePose


class PoseColumns:
    """Per-pose host scalars: floats for one pose, (B, 1, 1) device columns for a batch."""

    def __init__(self, src, ref, device):
        self.single = isinstance(src, FramePose) and isinstance(ref, FramePose)
        srcs = [src] if isinstance(src, FramePose) else list(src)
        refs = [ref] if isinstance(ref, FramePose) else list(ref)
        n = max(len(srcs), len(refs))
        if {len(srcs), len(refs)} - {1, n}:
            raise ValueError('source and reference pose batches differ in length')
        self.srcs, self.refs = srcs * (n // len(srcs)), refs * (n // len(refs))
        self.device = device

    def __len__(self):
        return len(self.srcs)

    def __call__(self, values):
        values = np.asarray(values, dtype=np.float64)
        if self.single:
            return float(values.reshape(-1)[0])
        return torch.as_tensor(values, device=self.device).view(-1, 1, 1)

    def angles(self, values):
        """Rotation angles for ``TorchGlobeWarp.rotate``: a float, or one per pose."""
        values = np.asarray(values, dtype=np.float64)
        return float(values.reshape(-1)[0]) if self.single else values

    def matrices(self, lons, g):
        """body_to_obs_matrix per pose; element (i, j) is ``self(m[:, i, j])``."""
        return np.stack([body_to_obs_matrix(g.pole_pa_rad, g.sub_obs_lat_rad, lon) for lon in lons])

    def mask(self, flags):
        """Per-pose booleans as a broadcasting device column."""
        return torch.as_tensor(np.asarray(flags, dtype=bool), device=self.device).view(-1, 1, 1)


def _fused_kernels(device):
    """Triton bilinear pull/scatter on CUDA (identical arithmetic), else None."""
    if not str(device).startswith('cuda'):
        return None
    try:
        from planetrecon.backends import triton_warp
    except ImportError:
        return None
    return triton_warp


class TorchGlobeWarp:
    def __init__(self, shape, model, device='cuda:0'):
        self.model = model
        self.device = device
        self.fused = _fused_kernels(device)
        self.h, self.w = shape
        self.y, self.x = torch.meshgrid(
            torch.arange(self.h, dtype=torch.float64, device=device)+.5,
            torch.arange(self.w, dtype=torch.float64, device=device)+.5, indexing='ij')

    def tensor(self, value):
        if torch.is_tensor(value):
            return value.to(device=self.device, dtype=torch.float64)
        return torch.tensor(np.ascontiguousarray(value), dtype=torch.float64, device=self.device)

    def poses(self, src, ref):
        return PoseColumns(src, ref, self.device)

    @staticmethod
    def rotate(x, y, angle):
        c, s = np.cos(angle), np.sin(angle)
        if np.ndim(angle):
            # One angle per pose in a batch: (B, 1, 1) columns.
            c, s = (torch.as_tensor(v, dtype=torch.float64, device=x.device).view(-1, 1, 1) for v in (c, s))
        return c*x-s*y, s*x+c*y

    @property
    def ld_power(self):
        return getattr(self.model, 'ld_power', 0.)

    def map(self, src, ref, *, limb_taper=None, x=None, y=None, gain=False, placement=False):
        """Mapped x, y and valid; with ``gain`` also each sample's limb-darkening gain
        (None when the model applies none); with ``placement`` then each globe sample's spin
        displacement and the part of it applied (px; geometry.limb.placement_weight)."""
        g = self.model.globe
        if limb_taper is None:
            limb_taper = getattr(self.model, 'limb_taper_mu', None)
        P = self.poses(src, ref)
        explicit = x is not None
        x, y = (self.x,self.y) if x is None else (x,y)
        static = np.array([not self.model.apply_surface or g.surface_rate_rad_s*(s.t_s-r.t_s) == 0
                           for s, r in zip(P.srcs, P.refs)])
        gain = gain and bool(self.ld_power)
        if static.any() or self.fused is None:
            sx, sy = x-P([p.cx for p in P.srcs]), P([p.cy for p in P.srcs])-y
        if static.any():
            angle = P.angles([r.field_angle_rad-s.field_angle_rad if self.model.apply_field else 0.
                              for s, r in zip(P.srcs, P.refs)])
            fx, fy = self.rotate(sx, sy, angle)
            fx, fy = fx+P([r.cx for r in P.refs]), P([r.cy for r in P.refs])-fy
            fixed = fx, fy, torch.isfinite(fx) & torch.isfinite(fy)
            if gain:
                fixed = (*fixed, torch.ones_like(fx))
            if placement:
                fixed = (*fixed, torch.zeros_like(fx), torch.zeros_like(fx))
            if static.all():
                return fixed
        if self.fused is not None:
            moved = self.fused_map(P, x if explicit else None, y if explicit else None, limb_taper, gain, placement)
            if not static.any():
                return moved
            keep = P.mask(static)
            return tuple(torch.where(keep, a, b) for a, b in zip(fixed, moved))
        if self.model.apply_field:
            sx, sy = self.rotate(sx, sy, P.angles([-s.field_angle_rad for s in P.srcs]))
        a, c = g.equatorial_radius_px, g.polar_radius_px
        ia, ic = 1/(a*a), 1/(c*c)
        r = P.matrices([g.sub_obs_lon(s.t_s) for s in P.srcs], g)
        q = [P(r[:,0,i])*sx+P(r[:,1,i])*sy for i in range(3)]
        d = [P(r[:,2,i]) for i in range(3)]
        aa = (r[:,2,0]**2+r[:,2,1]**2)*ia+r[:,2,2]**2*ic
        bb = 2*((q[0]*d[0]+q[1]*d[1])*ia+q[2]*d[2]*ic)
        cc = (q[0]**2+q[1]**2)*ia+q[2]**2*ic-1
        disc = bb*bb-4*P(aa)*cc
        t = torch.where(disc >= 0, (-bb+disc.clamp_min(0).sqrt())/P(np.maximum(2*aa,1e-30)), torch.nan)
        xb, yb, zb = [q[i]+t*d[i] for i in range(3)]
        nz = P(r[:,2,0])*(xb*ia)+P(r[:,2,1])*(yb*ia)+P(r[:,2,2])*(zb*ic)
        mu_src = nz / ((xb*ia)**2+(yb*ia)**2+(zb*ic)**2).sqrt().clamp_min(1e-30)
        on_globe = (disc >= 0) & torch.isfinite(t) & (nz >= -1e-12)
        # The CPU operator's longitude/latitude round trip, written as the radial
        # projection onto the ellipsoid it equals (no float64 transcendentals).
        scale = torch.where(on_globe, ((xb*xb+yb*yb)/(a*a)+zb*zb/(c*c)).sqrt(), torch.nan)
        xb, yb, zb = xb/scale, yb/scale, zb/scale
        r = P.matrices([g.sub_obs_lon(p.t_s) for p in P.refs], g)
        rx = P(r[:,0,0])*xb+P(r[:,0,1])*yb+P(r[:,0,2])*zb
        ry = P(r[:,1,0])*xb+P(r[:,1,1])*yb+P(r[:,1,2])*zb
        nz = P(r[:,2,0])*(xb*ia)+P(r[:,2,1])*(yb*ia)+P(r[:,2,2])*(zb*ic)
        nlen = ((xb*ia)**2+(yb*ia)**2+(zb*ic)**2).sqrt()
        visible = torch.isfinite(rx) & (nz/nlen.clamp_min(1e-30) >= -1e-12)
        mu_ref = nz/nlen.clamp_min(1e-30)
        if self.model.apply_field:
            angle = P.angles([p.field_angle_rad for p in P.refs])
            rx, ry = self.rotate(rx, ry, angle)
            sx, sy = self.rotate(sx, sy, angle)
        use = on_globe & visible
        cx, cy = P([p.cx for p in P.refs]), P([p.cy for p in P.refs])
        if gain:
            from planetrecon.geometry.limb import ld_ratio
            ratio = ld_ratio(torch.where(use, mu_ref, 1.), torch.where(use, mu_src, 1.), self.ld_power)
        if limb_taper is not None:
            blend = torch.ones_like(sx)
            for mu in (mu_src,mu_ref):
                u = (torch.where(use,mu,0.) / limb_taper).clamp(0.,1.).square()
                blend *= u*u*(3.-2.*u)
            x = sx+cx+blend*torch.where(blend > 0,rx-sx,0.)
            y = cy-sy-blend*torch.where(blend > 0,ry-sy,0.)
            moved = x, y, torch.isfinite(x)&torch.isfinite(y)
            if gain:
                moved = (*moved, 1.+blend*torch.where(blend > 0, ratio-1., 0.))
        else:
            blend = 1.
            x, y = torch.where(use,rx,sx)+cx, cy-torch.where(use,ry,sy)
            moved = x, y, torch.isfinite(x) & torch.isfinite(y) & (~on_globe | visible)
            if gain:
                moved = (*moved, torch.where(use, ratio, 1.))
        if placement:
            spin = torch.where(use, torch.hypot(rx-sx, ry-sy), 0.)
            moved = (*moved, spin, blend*spin)
        if not static.any():
            return moved
        # A mixed batch (e.g. the anchor frame itself) keeps the static mapping per pose.
        keep = P.mask(static)
        return tuple(torch.where(keep, a, b) for a, b in zip(fixed, moved))

    def fused_map(self, P, x, y, limb_taper, gain=False, placement=False):
        """The rotating-globe branch of ``map`` as one fused kernel; per-pose scalars in one table."""
        from planetrecon.backends import triton_warp as K
        from planetrecon.geometry.limb import LD_MU_FLOOR
        g, field = self.model.globe, self.model.apply_field
        params = np.zeros((len(P), K.PARAMETERS))
        same_ref = all(r is P.refs[0] for r in P.refs)
        if same_ref:
            r0 = P.refs[0]
            r0_cos, r0_sin = np.cos(r0.field_angle_rad), np.sin(r0.field_angle_rad)
            rr0 = body_to_obs_matrix(g.pole_pa_rad, g.sub_obs_lat_rad, g.sub_obs_lon(r0.t_s)).reshape(-1)
        ia = 1.0 / (g.equatorial_radius_px ** 2)
        ic = 1.0 / (g.polar_radius_px ** 2)
        for row, (s, r) in zip(params, zip(P.srcs, P.refs)):
            row[K.SRC_CX], row[K.SRC_CY] = s.cx, s.cy
            row[K.SRC_COS], row[K.SRC_SIN] = np.cos(-s.field_angle_rad), np.sin(-s.field_angle_rad)
            if same_ref:
                row[K.REF_CX], row[K.REF_CY] = r0.cx, r0.cy
                row[K.REF_COS], row[K.REF_SIN] = r0_cos, r0_sin
                row[K.RR:K.RR+9] = rr0
            else:
                row[K.REF_CX], row[K.REF_CY] = r.cx, r.cy
                row[K.REF_COS], row[K.REF_SIN] = np.cos(r.field_angle_rad), np.sin(r.field_angle_rad)
                row[K.RR:K.RR+9] = body_to_obs_matrix(g.pole_pa_rad, g.sub_obs_lat_rad, g.sub_obs_lon(r.t_s)).reshape(-1)
            rs = body_to_obs_matrix(g.pole_pa_rad, g.sub_obs_lat_rad, g.sub_obs_lon(s.t_s))
            aa = (rs[2, 0] ** 2 + rs[2, 1] ** 2) * ia + (rs[2, 2] ** 2) * ic
            row[K.AA4], row[K.DENOM] = 4 * aa, max(2 * aa, 1e-30)
            row[K.RS:K.RS+9] = rs.reshape(-1)
        ld_power = self.ld_power if gain else None
        ckey = (limb_taper, ld_power)
        cache = getattr(self, '_globe_constants_cache', None)
        if cache is None:
            cache = self._globe_constants_cache = {}
        constants = cache.get(ckey)
        if constants is None:
            a, c = g.equatorial_radius_px, g.polar_radius_px
            constants = torch.tensor(
                [1 / (a * a), 1 / (c * c), a * a, c * c,
                 1. if limb_taper is None else float(limb_taper),
                 0. if ld_power is None else float(ld_power), LD_MU_FLOOR],
                device=self.device, dtype=torch.float64,
            )
            cache[ckey] = constants
        out = K.globe_map(torch.as_tensor(params, device=self.device), (self.h, self.w), g, x=x, y=y,
                          dtype=getattr(self, '_map_precision', None), source_globe=getattr(self, '_source_globe', False),
                          field=field, limb_taper=limb_taper, ld_power=ld_power,
                          placement=placement, constants=constants)
        return tuple(o[0] for o in out) if P.single else out

    def corners(self, x, y, valid, shape=None):
        """Bilinear destination pixels and weights, flattened per frame (leading batch axes kept)."""
        lead = x.shape[:-2]
        h, w = (self.h, self.w) if shape is None else shape
        x, y = x-.5, y-.5
        finite = torch.isfinite(x) & torch.isfinite(y)
        x, y = torch.where(finite,x,-2.), torch.where(finite,y,-2.)
        x = torch.where((x-x.round()).abs() < 1e-10,x.round(),x)
        y = torch.where((y-y.round()).abs() < 1e-10,y.round(),y)
        ix, iy = x.floor().long(), y.floor().long()
        fx, fy = x-ix, y-iy
        for dy, wy in ((0,1-fy),(1,fy)):
            for dx, wx in ((0,1-fx),(1,fx)):
                xx, yy = ix+dx, iy+dy
                keep = valid & (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
                yield ((yy.clamp(0,h-1)*w+xx.clamp(0,w-1)).reshape(*lead, -1),
                       (wy*wx*keep).reshape(*lead, -1))

    def render_tensor(self, image, src, ref, *, per_pose=False, gain_channels=None):
        """Pull ``image`` through the mapping; ``per_pose`` images carry the batch axis first.

        Moved globe light returns to the source's limb darkening (the inverse of
        the accumulation gain). ``gain_channels`` limits that to the first channels
        (later channels are support, and 0 means the image is support).
        """
        image = self.tensor(image) if not isinstance(image,torch.Tensor) else image
        x, y, valid, *gain = self.prediction_map(src, ref, gain_channels != 0)
        lead = x.shape[:-2]
        def brightness(out):
            # ``out`` is (*lead, h*w or h, w, C); gain is (*lead, h, w).
            if not gain:
                return out
            scale = gain[0].reshape(*lead, *out.shape[len(lead):-1], 1).to(out.dtype)
            if gain_channels is None:
                return out.div_(scale)
            out[..., :gain_channels].div_(scale)
            return out
        if self.fused is not None:
            out = brightness(self.fused.pull(image, x, y, valid, per_pose))
            return out.reshape(*lead, *(image.shape[len(lead):] if per_pose else image.shape))
        if per_pose:
            flat = image.reshape(*lead, self.h*self.w, -1)
            rows = torch.arange(flat.shape[0], device=self.device)[:, None]
            gather = lambda index: flat[rows, index]
        else:
            flat = image.reshape(self.h*self.w, -1)
            gather = lambda index: flat[index]
        out = None
        for index, weight in self.corners(x,y,valid):
            part = gather(index)*weight[..., None]
            out = part if out is None else out+part
        out = brightness(out)
        shape = image.shape[len(lead):] if per_pose else image.shape
        return out.reshape(*lead, *shape)

    def prediction_map(self, src, ref, gain):
        """``map(src, ref, gain=gain)`` for rendering a prediction: float64, because it feeds
        registration decisions. The fused kernel also returns the visible near-side globe at
        each source pose, kept for ``last_source_globe``.
        """
        self._map_precision = torch.float64
        self._source_globe = type(self).map is TorchGlobeWarp.map and not isinstance(src, FramePose)
        self._last_source_globe = None
        try:
            out = self.map(src, ref, gain=gain)
        finally:
            self._map_precision = None
            wanted, self._source_globe = self._source_globe, False
        columns = 3 + bool(gain and self.ld_power)
        if wanted and len(out) > columns:  # Every pose moved: the kernel's mask came back.
            self._last_source_globe = (list(src), ref, out[columns])
        return out[:columns]

    def last_source_globe(self, poses, ref):
        """The visible near-side globe pixels at ``poses`` from the last prediction rendered
        against ``ref`` at exactly those poses, or None."""
        last = getattr(self, '_last_source_globe', None)
        if last is None or last[1] != ref or last[0] != list(poses):
            return None
        return last[2]

    def render(self, image, src, ref, *, gain_channels=None):
        return self.render_tensor(image, src, ref, gain_channels=gain_channels).cpu().numpy()


class TorchGlobeAccumulator(TorchGlobeWarp):
    def __init__(self, shape, model, color, accum, weight, demosaic_accum, demosaic_weight, device='cuda:0',
                 grid=None):
        """``grid`` (``drizzle.OutputGrid``): the sums and reference-geometry maps are on its output pixels."""
        super().__init__(shape,model,device)
        self.grid = grid
        self.out_shape = (self.h, self.w) if grid is None else grid.shape
        self.out_pixels = self.out_shape[0]*self.out_shape[1]
        self.accum, self.weight = self.tensor(accum), self.tensor(weight)
        self.demosaic_accum = None if demosaic_accum is None else self.tensor(demosaic_accum)
        self.demosaic_weight = None if demosaic_weight is None else self.tensor(demosaic_weight)
        self.channels = None
        self.bin_accum = self.bin_weight = None
        if is_bayer(color):
            labels = cfa_labels(*shape, color)
            self.channels = torch.as_tensor(np.where(labels=='R',0,np.where(labels=='G',1,2)),
                                            device=self.device).flatten()

    def sample_map(self, pose, ref, sample_xy=None, gain=False, placement=False):
        """Where samples are deposited: limb-tapered (see ``model.deposition_model``)."""
        coords = {} if sample_xy is None else {'x':self.tensor(sample_xy[0]),'y':self.tensor(sample_xy[1])}
        taper = getattr(self.model, 'deposit_limb_taper_mu', None)
        if taper:
            coords['limb_taper'] = taper
        return self.map(pose,ref,gain=gain,placement=placement,**coords)

    def placed_sample_map(self, pose, ref, sample_xy=None):
        """``sample_map`` with gain, then each sample's weight for globe light kept off its spin
        position (geometry.limb.placement_weight), or None where every sample is within tolerance."""
        from planetrecon.geometry.limb import placement_share
        *mapped, spin, moved = self.sample_map(pose, ref, sample_xy, gain=True, placement=True)
        return (*mapped, placement_share(spin - moved))

    def add_layer_coverage(self, index, weighted):
        pass

    def layer_labels(self):
        """Per-source-pixel layer labels for the fused scatter (None without layers)."""
        return None, (0, 0, 0), None

    # Bytes of staged rank-bin weight maps per fused scatter call.
    BIN_TABLE = 1 << 28

    def _bin_table(self, frame_bins, slots):
        """Fused scatter's rank-bin tables for frames' [(accumulator, weight map)] lists."""
        index = np.full((len(frame_bins), slots), -1, dtype=np.int32)
        zero = None
        rows = []
        for f, entries in enumerate(frame_bins):
            for s, (k, weight) in enumerate(entries):
                index[f, s] = k
                rows.append(self.tensor(weight).reshape(-1))
            if len(entries) < slots:
                if zero is None:
                    zero = torch.zeros(self.out_pixels, dtype=torch.float64, device=self.device)
                rows.extend([zero] * (slots - len(entries)))
        maps = torch.stack(rows).view(len(frame_bins), slots, -1)
        return (index, maps,
                self.bin_accum.view(len(self.bin_accum), -1), self.bin_weight.view(len(self.bin_weight), -1))

    def enable_bins(self, bin_accum, bin_weight):
        """Resident Fourier-weighting rank-bin sums, (accumulators, ...) like ``accum``/``weight``."""
        self.bin_accum, self.bin_weight = self.tensor(bin_accum), self.tensor(bin_weight)

    def add(self, frame, pose, ref, score, demo=None, sample_xy=None, bins=None):
        """Scatter one frame, or a batch when ``pose`` is a sequence.

        ``score`` is a scalar or a reference-geometry map per frame (batches:
        shape (B,) or (B, h, w)). ``bins`` (after ``enable_bins``) lists each
        frame's [(accumulator, reference-geometry weight map)] for Fourier
        weighting; a batch passes one list per frame. Every frame is mapped
        once. Returns whether each frame covered any pixel.
        """
        batch = not isinstance(pose, FramePose)
        lead = (len(pose),) if batch else ()
        values = self.tensor(frame).reshape(*lead, self.h*self.w, -1)
        demo = None if demo is None else self.tensor(demo).reshape(*lead, -1, 3)
        n = lead[0] if batch else 1
        x, y, valid, *gain, placed = self.placed_sample_map(pose, ref, sample_xy)
        if self.grid is not None:
            x, y = self.grid.edges(x, 1), self.grid.edges(y, 0)
        if gain:
            # Limb-darkening compensation scales each moved sample (geometry.limb).
            gain = gain[0].reshape(n, -1, 1)
            values = values.reshape(n, self.h*self.w, -1) * gain
            demo = None if demo is None else demo.reshape(n, -1, 3) * gain
            values = values if batch else values[0]
            demo = None if demo is None else (demo if batch else demo[0])
        if self.fused is not None:
            score = self.tensor(score)
            score = score.reshape(n) if score.numel() == n else score.reshape(n, -1)
            x, y, valid = (a.reshape(-1, self.h, self.w).expand(n, self.h, self.w) for a in (x, y, valid))
            labels, codes, layer_sums = self.layer_labels()
            labels = None if labels is None else labels.reshape(-1, self.h*self.w).expand(n, -1)
            values = values.reshape(n, self.h*self.w, -1)
            demo = None if demo is None else demo.reshape(n, -1, 3)
            frame_bins = ((bins if batch else [bins]) if bins and self.bin_accum is not None else None)
            slots = max((len(b) for b in frame_bins or ()), default=0)
            # One pass adds each sample to the main sums and to every rank bin its frame falls in.
            # The bin weight maps (frames, slots, output pixels) are staged in bounded chunks of frames.
            chunk = max(1, self.BIN_TABLE // max(1, slots*self.out_pixels*8)) if slots else n
            covered = []
            for begin in range(0, n, chunk):
                part = slice(begin, min(n, begin + chunk))
                table = None
                if slots:
                    table = self._bin_table(frame_bins[part], slots)
                covered.append(self.fused.scatter(
                    x[part], y[part], valid[part], values[part], score[part],
                    (self.accum.view(-1), self.weight.view(-1),
                     None if self.demosaic_accum is None else self.demosaic_accum.view(-1),
                     None if self.demosaic_weight is None else self.demosaic_weight.view(-1)),
                    demo=None if demo is None else demo[part], cfa=self.channels,
                    labels=None if labels is None else labels[part], layer_sums=layer_sums,
                    layer_codes=codes, bins=table,
                    sample_weight=None if placed is None else placed.reshape(n, -1)[part], shape=self.out_shape))
            covered = torch.cat(covered)
            return (covered > 0).tolist() if batch else bool(covered[0] > 0)
        members = {}  # accumulator -> ([frame positions], [weight maps])
        for position, frame_bins in enumerate((bins if batch else [bins]) if bins else []):
            for k, weight in frame_bins:
                members.setdefault(k, ([], []))
                members[k][0].append(position)
                members[k][1].append(weight)
        corners = list(self.corners(x, y, valid, self.out_shape))
        if placed is not None:
            placed = placed.reshape(*lead, -1)
            corners = [(index, weight * placed) for index, weight in corners]
        covered = self._scatter_corners(corners, values, demo, score, lead,
                                        (self.accum, self.weight, self.demosaic_accum, self.demosaic_weight), True)
        for k, (positions, weights) in members.items():
            maps = torch.zeros((n, self.out_pixels), dtype=torch.float64, device=self.device)
            maps[positions] = torch.stack([self.tensor(m).reshape(-1) for m in weights])
            self._scatter_corners(corners, values, None, maps if batch else maps[0], lead,
                                  (self.bin_accum[k], self.bin_weight[k], None, None), False)
        return (covered > 0).tolist() if batch else bool(covered > 0)

    def _scatter_corners(self, corners, values, demo, score, lead, sums, layers):
        """Bilinear scatter of mapped corners into ``sums`` = (accum, weight, demosaic_accum, demosaic_weight)."""
        accum, weights, demosaic_accum, demosaic_weight = sums
        batch = bool(lead)
        covered = torch.zeros(lead, dtype=torch.float64, device=self.device)
        # A per-pixel score (reference geometry) applies at each destination pixel.
        score_map = None
        if torch.is_tensor(score) and score.ndim > len(lead):
            score_map = score.reshape(*lead, -1)
        elif batch:
            score = self.tensor(score).reshape(-1, 1)
        rows = torch.arange(lead[0], device=self.device)[:, None] if batch else None
        for index, weight in corners:
            covered += weight.sum(-1)
            if score_map is None:
                weighted = weight*score
            else:
                weighted = weight*(score_map[rows, index] if batch else score_map[index])
            flat_index, flat_weighted = index.reshape(-1), weighted.reshape(-1)
            if self.channels is not None:
                dest = (index*3+self.channels).reshape(-1)
                accum.view(-1).scatter_add_(0,dest,flat_weighted*values[...,0].reshape(-1))
                weights.view(-1).scatter_add_(0,dest,flat_weighted)
            else:
                channels = values.shape[-1]
                dest = flat_index[:,None].expand(-1,channels)
                accum.view(-1,channels).scatter_add_(0,dest,flat_weighted[:,None]*values.reshape(-1,channels))
                weights.view(-1,channels).scatter_add_(0,dest,flat_weighted[:,None].expand(-1,channels))
            if demo is not None:
                dest = flat_index[:,None].expand(-1,3)
                demosaic_accum.view(-1,3).scatter_add_(0,dest,flat_weighted[:,None]*demo.reshape(-1,3))
                demosaic_weight.view(-1,3).scatter_add_(0,dest,flat_weighted[:,None].expand(-1,3))
            if layers:
                self.add_layer_coverage(flat_index,flat_weighted)
        return covered

    def _detach(self, a):
        if a is None:
            return None
        return a.cpu().numpy().copy() if a.device.type == 'cpu' else a.cpu().numpy()

    def download(self):
        # Detached snapshots: later device updates cannot mutate UI/checkpoints.
        return tuple(self._detach(a) for a in
                     (self.accum,self.weight,self.demosaic_accum,self.demosaic_weight))

    def download_bins(self):
        """Detached rank-bin sums (bin_accum, bin_weight), or (None, None) without Fourier weighting."""
        return tuple(self._detach(a) for a in (self.bin_accum, self.bin_weight))
