"""Fused kernels of the motion models: bilinear pull and scatter, and the rotating-globe map.

The pull (TorchGlobeWarp.render_tensor) replaces the four corner index/weight tensors,
their gathers and the weighted sums. Its arithmetic and order follow
``TorchGlobeWarp.corners`` and ``render_tensor`` exactly (no fused multiply-adds), so
results are identical. The scatter deposits samples into float64 sums; rank bins go
through per-frame staging (see ``scatter``). The globe map's precision is described in
``backends.precision``.
"""
import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _pull(x_ptr, y_ptr, valid_ptr, image_ptr, out_ptr, plane, frame_stride,
          H: tl.constexpr, W: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr):
    pixel = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inside = pixel < plane
    frame = tl.program_id(1).to(tl.int64)
    i = frame * plane + pixel
    x = tl.load(x_ptr + i, inside, other=0.) - .5
    y = tl.load(y_ptr + i, inside, other=0.) - .5
    valid = tl.load(valid_ptr + i, inside, other=0) != 0
    finite = (x == x) & (y == y) & (tl.abs(x) < float('inf')) & (tl.abs(y) < float('inf'))
    x = tl.where(finite, x, -2.)
    y = tl.where(finite, y, -2.)
    rx = libdevice.rint(x)
    ry = libdevice.rint(y)
    x = tl.where(tl.abs(x - rx) < 1e-10, rx, x)
    y = tl.where(tl.abs(y - ry) < 1e-10, ry, y)
    fx0 = libdevice.floor(x)
    fy0 = libdevice.floor(y)
    ix = fx0.to(tl.int64)
    iy = fy0.to(tl.int64)
    fx = x - fx0
    fy = y - fy0
    base = frame * frame_stride
    if C <= 4:
        o0 = tl.zeros((BLOCK,), dtype=tl.float64)
        o1 = tl.zeros((BLOCK,), dtype=tl.float64)
        o2 = tl.zeros((BLOCK,), dtype=tl.float64)
        o3 = tl.zeros((BLOCK,), dtype=tl.float64)
        for dy in tl.static_range(2):
            wy = fy if dy == 1 else 1. - fy
            for dx in tl.static_range(2):
                wx = fx if dx == 1 else 1. - fx
                xx = ix + dx
                yy = iy + dy
                keep = valid & (xx >= 0) & (xx < W) & (yy >= 0) & (yy < H)
                load_mask = inside & keep
                index = tl.minimum(tl.maximum(yy, 0), H - 1) * W + tl.minimum(tl.maximum(xx, 0), W - 1)
                weight = wy * wx * keep.to(tl.float64)
                addr = image_ptr + base + index * C
                v0 = tl.load(addr + 0, load_mask, other=0.)
                p0 = v0 * weight
                o0 = p0 if (dy == 0 and dx == 0) else o0 + p0
                if C > 1:
                    v1 = tl.load(addr + 1, load_mask, other=0.)
                    p1 = v1 * weight
                    o1 = p1 if (dy == 0 and dx == 0) else o1 + p1
                if C > 2:
                    v2 = tl.load(addr + 2, load_mask, other=0.)
                    p2 = v2 * weight
                    o2 = p2 if (dy == 0 and dx == 0) else o2 + p2
                if C > 3:
                    v3 = tl.load(addr + 3, load_mask, other=0.)
                    p3 = v3 * weight
                    o3 = p3 if (dy == 0 and dx == 0) else o3 + p3
        tl.store(out_ptr + i * C + 0, o0, inside)
        if C > 1:
            tl.store(out_ptr + i * C + 1, o1, inside)
        if C > 2:
            tl.store(out_ptr + i * C + 2, o2, inside)
        if C > 3:
            tl.store(out_ptr + i * C + 3, o3, inside)
    else:
        for c in tl.static_range(C):
            out = tl.zeros((BLOCK,), dtype=tl.float64)
            for dy in tl.static_range(2):
                wy = fy if dy == 1 else 1. - fy
                for dx in tl.static_range(2):
                    wx = fx if dx == 1 else 1. - fx
                    xx = ix + dx
                    yy = iy + dy
                    keep = valid & (xx >= 0) & (xx < W) & (yy >= 0) & (yy < H)
                    index = tl.minimum(tl.maximum(yy, 0), H - 1) * W + tl.minimum(tl.maximum(xx, 0), W - 1)
                    value = tl.load(image_ptr + base + index * C + c, inside & keep, other=0.)
                    weight = wy * wx * keep.to(tl.float64)
                    part = value * weight
                    out = part if (dy == 0 and dx == 0) else out + part
            tl.store(out_ptr + i * C + c, out, inside)


def pull(image, x, y, valid, per_pose):
    """Bilinear pull of (h, w[, C]) or per-pose (B, h, w[, C]) images at mapped detector coordinates."""
    h, w = x.shape[-2:]
    lead = x.shape[:-2]
    n = int(np.prod(lead)) if lead else 1
    channels = image.shape[-1] if image.ndim == (len(lead) if per_pose else 0) + 3 else 1
    image = image.contiguous()
    x, y = x.contiguous(), y.contiguous()
    valid = valid.expand(x.shape).contiguous()
    valid = valid.view(torch.uint8) if valid.dtype == torch.bool else valid.to(torch.uint8)
    # Weights follow the float64 coordinates; values keep the image precision.
    out = torch.empty((*lead, h, w, channels), device=x.device, dtype=image.dtype)
    plane, block = h * w, 256
    _pull[(triton.cdiv(plane, block), n)](x, y, valid, image, out, plane,
                                          plane * channels if per_pose else 0,
                                          H=h, W=w, C=channels, BLOCK=block, enable_fp_fusion=False)
    return out


@triton.jit
def _scatter(x_ptr, y_ptr, valid_ptr, sw_ptr, values_ptr, score_ptr, demo_ptr, cfa_ptr, labels_ptr,
             accum_ptr, weight_ptr, demo_accum_ptr, demo_weight_ptr, globe_ptr, ring_ptr, covered_ptr,
             plane, H: tl.constexpr, W: tl.constexpr, C: tl.constexpr, SCORE_MAP: tl.constexpr,
             CFA: tl.constexpr, DEMO: tl.constexpr, LAYERS: tl.constexpr, GLOBE: tl.constexpr,
             NEAR: tl.constexpr, FAR: tl.constexpr, SW: tl.constexpr, BLOCK: tl.constexpr):
    source = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inside = source < plane
    frame = tl.program_id(1).to(tl.int64)
    i = frame * plane + source
    x = tl.load(x_ptr + i, inside, other=0.) - .5
    y = tl.load(y_ptr + i, inside, other=0.) - .5
    valid = (tl.load(valid_ptr + i, inside, other=0) != 0) & inside
    finite = (x == x) & (y == y) & (tl.abs(x) < float('inf')) & (tl.abs(y) < float('inf'))
    x = tl.where(finite, x, -2.)
    y = tl.where(finite, y, -2.)
    rx = libdevice.rint(x)
    ry = libdevice.rint(y)
    x = tl.where(tl.abs(x - rx) < 1e-10, rx, x)
    y = tl.where(tl.abs(y - ry) < 1e-10, ry, y)
    fx0 = libdevice.floor(x)
    fy0 = libdevice.floor(y)
    ix = fx0.to(tl.int64)
    iy = fy0.to(tl.int64)
    fx = x - fx0
    fy = y - fy0
    if not SCORE_MAP:
        scalar = tl.load(score_ptr + frame)
    if SW:
        share = tl.load(sw_ptr + i, inside, other=0.)
    if LAYERS:
        label = tl.load(labels_ptr + i, inside, other=0)
    if CFA:
        channel = tl.load(cfa_ptr + source, inside, other=0)
        sample = tl.load(values_ptr + i, inside, other=0.)
    else:
        val0 = tl.load(values_ptr + i * C + 0, inside, other=0.)
        if C > 1:
            val1 = tl.load(values_ptr + i * C + 1, inside, other=0.)
        if C > 2:
            val2 = tl.load(values_ptr + i * C + 2, inside, other=0.)
    if DEMO:
        d0 = tl.load(demo_ptr + i * 3 + 0, inside, other=0.)
        d1 = tl.load(demo_ptr + i * 3 + 1, inside, other=0.)
        d2 = tl.load(demo_ptr + i * 3 + 2, inside, other=0.)
    covered = tl.zeros((BLOCK,), dtype=tl.float64)
    for dy in tl.static_range(2):
        wy = fy if dy == 1 else 1. - fy
        for dx in tl.static_range(2):
            wx = fx if dx == 1 else 1. - fx
            xx = ix + dx
            yy = iy + dy
            keep = valid & (xx >= 0) & (xx < W) & (yy >= 0) & (yy < H)
            index = tl.minimum(tl.maximum(yy, 0), H - 1) * W + tl.minimum(tl.maximum(xx, 0), W - 1)
            weight = wy * wx * keep.to(tl.float64)
            if SW:
                weight = weight * share
            covered += weight
            if SCORE_MAP:
                weighted = weight * tl.load(score_ptr + frame * (H * W) + index, keep, other=0.)
            else:
                weighted = weight * scalar
            add = keep & (weighted != 0.)
            if CFA:
                dest = index * 3 + channel
                tl.atomic_add(accum_ptr + dest, weighted * sample, add)
                tl.atomic_add(weight_ptr + dest, weighted, add)
            else:
                tl.atomic_add(accum_ptr + index * C + 0, weighted * val0, add)
                tl.atomic_add(weight_ptr + index * C + 0, weighted, add)
                if C > 1:
                    tl.atomic_add(accum_ptr + index * C + 1, weighted * val1, add)
                    tl.atomic_add(weight_ptr + index * C + 1, weighted, add)
                if C > 2:
                    tl.atomic_add(accum_ptr + index * C + 2, weighted * val2, add)
                    tl.atomic_add(weight_ptr + index * C + 2, weighted, add)
                if C > 3:
                    for c in tl.static_range(3, C):
                        value = tl.load(values_ptr + i * C + c, inside, other=0.)
                        tl.atomic_add(accum_ptr + index * C + c, weighted * value, add)
                        tl.atomic_add(weight_ptr + index * C + c, weighted, add)
            if DEMO:
                tl.atomic_add(demo_accum_ptr + index * 3 + 0, weighted * d0, add)
                tl.atomic_add(demo_weight_ptr + index * 3 + 0, weighted, add)
                tl.atomic_add(demo_accum_ptr + index * 3 + 1, weighted * d1, add)
                tl.atomic_add(demo_weight_ptr + index * 3 + 1, weighted, add)
                tl.atomic_add(demo_accum_ptr + index * 3 + 2, weighted * d2, add)
                tl.atomic_add(demo_weight_ptr + index * 3 + 2, weighted, add)
            if LAYERS:
                tl.atomic_add(globe_ptr + index, weighted, add & (label == GLOBE))
                tl.atomic_add(ring_ptr + index, weighted, add & ((label == NEAR) | (label == FAR)))
    block_cov = tl.sum(tl.where(inside, covered, 0.))
    if block_cov != 0.:
        tl.atomic_add(covered_ptr + frame, block_cov)


@triton.jit
def _stage(x_ptr, y_ptr, valid_ptr, sw_ptr, values_ptr, cfa_ptr, stage_ptr, plane,
           H: tl.constexpr, W: tl.constexpr, C: tl.constexpr, NS: tl.constexpr, CFA: tl.constexpr,
           SW: tl.constexpr, BLOCK: tl.constexpr):
    """Each frame's unweighted bilinear deposit into its own staging rows (frame, pixel, NS):
    CFA (acc R G B, weight R G B) or (acc 0..C-1, weight)."""
    source = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inside = source < plane
    frame = tl.program_id(1).to(tl.int64)
    row = frame * (H * W)
    i = frame * plane + source
    x = tl.load(x_ptr + i, inside, other=0.) - .5
    y = tl.load(y_ptr + i, inside, other=0.) - .5
    valid = (tl.load(valid_ptr + i, inside, other=0) != 0) & inside
    finite = (x == x) & (y == y) & (tl.abs(x) < float('inf')) & (tl.abs(y) < float('inf'))
    x = tl.where(finite, x, -2.)
    y = tl.where(finite, y, -2.)
    rx = libdevice.rint(x)
    ry = libdevice.rint(y)
    x = tl.where(tl.abs(x - rx) < 1e-10, rx, x)
    y = tl.where(tl.abs(y - ry) < 1e-10, ry, y)
    fx0 = libdevice.floor(x)
    fy0 = libdevice.floor(y)
    ix = fx0.to(tl.int64)
    iy = fy0.to(tl.int64)
    fx = x - fx0
    fy = y - fy0
    if CFA:
        channel = tl.load(cfa_ptr + source, inside, other=0)
        sample = tl.load(values_ptr + i, inside, other=0.)
    else:
        val0 = tl.load(values_ptr + i * C + 0, inside, other=0.)
        if C > 1:
            val1 = tl.load(values_ptr + i * C + 1, inside, other=0.)
        if C > 2:
            val2 = tl.load(values_ptr + i * C + 2, inside, other=0.)
    if SW:
        share = tl.load(sw_ptr + i, inside, other=0.)
    for dy in tl.static_range(2):
        wy = fy if dy == 1 else 1. - fy
        for dx in tl.static_range(2):
            wx = fx if dx == 1 else 1. - fx
            xx = ix + dx
            yy = iy + dy
            keep = valid & (xx >= 0) & (xx < W) & (yy >= 0) & (yy < H)
            index = tl.minimum(tl.maximum(yy, 0), H - 1) * W + tl.minimum(tl.maximum(xx, 0), W - 1)
            weight = wy * wx * keep.to(tl.float64)
            if SW:
                weight = weight * share
            add = keep & (weight != 0.)
            out = stage_ptr + (row + index) * NS
            if CFA:
                tl.atomic_add(out + channel, weight * sample, add)
                tl.atomic_add(out + 3 + channel, weight, add)
            else:
                tl.atomic_add(out + 0, weight * val0, add)
                if C > 1:
                    tl.atomic_add(out + 1, weight * val1, add)
                if C > 2:
                    tl.atomic_add(out + 2, weight * val2, add)
                if C > 3:
                    for c in tl.static_range(3, C):
                        tl.atomic_add(out + c, weight * tl.load(values_ptr + i * C + c, inside, other=0.), add)
                tl.atomic_add(out + C, weight, add)


@triton.jit
def _bins(stage_ptr, starts_ptr, bin_of_ptr, pair_frame_ptr, pair_slot_ptr, bin_map_ptr, bin_accum_ptr,
          bin_weight_ptr, runs, slots, bin_stride, plane, C: tl.constexpr, NS: tl.constexpr, CFA: tl.constexpr,
          BLOCK: tl.constexpr):
    """Rank bins from the staged frames: each program owns its pixels (no atomics).

    For each bin, the (frame, slot) pairs that fall in it (``starts`` delimits their run)
    are weighted by their destination maps and added to the bin's sums once.
    """
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inside = p < plane
    K: tl.constexpr = 3 if CFA else C
    q = p.to(tl.int64) * K
    for r in range(0, runs):
        k = tl.load(bin_of_ptr + r).to(tl.int64)
        b0 = tl.zeros((BLOCK,), dtype=tl.float64)
        b1 = tl.zeros((BLOCK,), dtype=tl.float64)
        b2 = tl.zeros((BLOCK,), dtype=tl.float64)
        v0 = tl.zeros((BLOCK,), dtype=tl.float64)
        v1 = tl.zeros((BLOCK,), dtype=tl.float64)
        v2 = tl.zeros((BLOCK,), dtype=tl.float64)
        for j in range(tl.load(starts_ptr + r), tl.load(starts_ptr + r + 1)):
            f = tl.load(pair_frame_ptr + j).to(tl.int64)
            m = tl.load(bin_map_ptr + (f * slots + tl.load(pair_slot_ptr + j)) * plane + p, inside, other=0.)
            st = stage_ptr + (f * plane + p) * NS
            b0 += m * tl.load(st + 0, inside, other=0.)
            if K > 1:
                b1 += m * tl.load(st + 1, inside, other=0.)
            if K > 2:
                b2 += m * tl.load(st + 2, inside, other=0.)
            if CFA:
                v0 += m * tl.load(st + 3, inside, other=0.)
                v1 += m * tl.load(st + 4, inside, other=0.)
                v2 += m * tl.load(st + 5, inside, other=0.)
            else:
                v0 += m * tl.load(st + C, inside, other=0.)
        base = bin_accum_ptr + k * bin_stride + q
        vase = bin_weight_ptr + k * bin_stride + q
        tl.store(base, tl.load(base, inside, other=0.) + b0, inside)
        if K > 1:
            tl.store(base + 1, tl.load(base + 1, inside, other=0.) + b1, inside)
        if K > 2:
            tl.store(base + 2, tl.load(base + 2, inside, other=0.) + b2, inside)
        if CFA:
            tl.store(vase, tl.load(vase, inside, other=0.) + v0, inside)
            tl.store(vase + 1, tl.load(vase + 1, inside, other=0.) + v1, inside)
            tl.store(vase + 2, tl.load(vase + 2, inside, other=0.) + v2, inside)
        else:
            for c in tl.static_range(K):
                tl.store(vase + c, tl.load(vase + c, inside, other=0.) + v0, inside)


# Bytes of per-frame staging rows per pass; further frames are staged in later passes.
STAGE_BYTES = 1 << 28


def scatter(x, y, valid, values, score, sums, *, demo=None, cfa=None, labels=None, layer_sums=None,
            layer_codes=(0, 0, 0), bins=None, sample_weight=None, shape=None):
    """Accumulate frames (B, h, w) at mapped coordinates into resident sums.

    ``values`` is (B, hw, C); ``score`` (B,) per frame or (B, hw) in destination
    geometry; ``sums`` = (accum, weight, demosaic_accum, demosaic_weight).
    ``bins`` = (slots (B, S) int32, maps (B, S, hw) float64, bin_accum, bin_weight)
    also adds each frame into up to S rank-bin sums (slot -1: none): bin k of
    ``bin_accum``/``bin_weight`` (k, ...) like ``accum``/``weight`` gets the frame
    weighted by its destination map instead of ``score``, from the same corners.
    ``sample_weight`` (B, hw), if given, scales each source sample's share in every sum.
    ``shape`` is the destination (H, W), by default the source's; destination maps have its pixels.
    Returns the bilinear coverage of each frame.

    The main, demosaic and layer sums take each corner directly (they stay in cache).
    Rank-bin weights apply at the destination pixel, so for bins each frame is staged
    once unweighted, then one atomic-free pass weights it by every bin's map there:
    the same sums up to the order of the floating-point additions, without 16 bins'
    worth of atomics per corner.
    """
    h, w = x.shape[-2:]
    n = values.shape[0]
    channels = values.shape[-1]
    plane = h * w
    out_h, out_w = (h, w) if shape is None else shape
    out_plane = out_h * out_w
    x = x.expand(n, h, w).contiguous()
    y = y.expand(n, h, w).contiguous()
    valid = valid.expand(n, h, w).contiguous()
    valid = valid.view(torch.uint8) if valid.dtype == torch.bool else valid.to(torch.uint8)
    covered = torch.zeros(n, device=x.device, dtype=torch.float64)
    accum, weight, demo_accum, demo_weight = sums
    dummy = covered
    globe, ring = layer_sums if layer_sums is not None else (dummy, dummy)
    block = 256
    shares = dummy if sample_weight is None else sample_weight.reshape(n, plane).contiguous()
    values_c = values.contiguous()
    _scatter[(triton.cdiv(plane, block), n)](
        x, y, valid, shares, values_c, score.contiguous(),
        dummy if demo is None else demo.contiguous(), dummy if cfa is None else cfa,
        dummy if labels is None else labels.contiguous(),
        accum, weight, dummy if demo_accum is None else demo_accum, dummy if demo_weight is None else demo_weight,
        globe, ring, covered, plane, H=out_h, W=out_w, C=channels, SCORE_MAP=score.ndim == 2,
        CFA=cfa is not None, DEMO=demo is not None, LAYERS=labels is not None,
        GLOBE=layer_codes[0], NEAR=layer_codes[1], FAR=layer_codes[2], SW=sample_weight is not None, BLOCK=block,
        enable_fp_fusion=False)
    if bins is None:
        return covered
    bin_slots, bin_maps, bin_accum, bin_weight = bins
    table = bin_slots if isinstance(bin_slots, np.ndarray) else bin_slots.cpu().numpy()
    slots, bin_stride = table.shape[1], bin_accum[0].numel()
    bin_maps = bin_maps.contiguous()
    columns = 6 if cfa is not None else channels + 1
    chunk = max(1, STAGE_BYTES // (out_plane * columns * 8))
    stage = torch.empty((min(n, chunk), out_plane, columns), device=x.device, dtype=torch.float64)
    for begin in range(0, n, chunk):
        end = min(n, begin + chunk)
        part = stage[:end - begin]
        part.zero_()
        _stage[(triton.cdiv(plane, block), end - begin)](
            x[begin:end], y[begin:end], valid[begin:end], shares[begin:end] if sample_weight is not None else dummy,
            values_c[begin:end], dummy if cfa is None else cfa, part, plane, H=out_h, W=out_w, C=channels,
            NS=columns, CFA=cfa is not None, SW=sample_weight is not None, BLOCK=block, enable_fp_fusion=False)
        pairs = sorted((int(k), f, s) for f, row in enumerate(table[begin:end]) for s, k in enumerate(row) if k >= 0)
        if not pairs:
            continue
        keys = np.array([k for k, _, _ in pairs])
        runs = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
        host = np.concatenate([np.r_[runs, len(pairs)], keys[runs], [f for _, f, _ in pairs],
                               [s for _, _, s in pairs]]).astype(np.int32)
        table_device = torch.as_tensor(host, device=x.device)
        nr = len(runs)
        starts, bin_of = table_device[:nr + 1], table_device[nr + 1:2 * nr + 1]
        pair_frame, pair_slot = table_device[2 * nr + 1:2 * nr + 1 + len(pairs)], table_device[2 * nr + 1 + len(pairs):]
        _bins[(triton.cdiv(out_plane, 128),)](
            part, starts, bin_of, pair_frame, pair_slot, bin_maps[begin:end], bin_accum, bin_weight,
            nr, slots, bin_stride, out_plane, C=channels, NS=columns, CFA=cfa is not None, BLOCK=128, num_warps=4)
    return covered


# Per-pose parameters of the rotating-globe mapping (TorchGlobeWarp.map), one row per pose.
SRC_CX, SRC_CY, SRC_COS, SRC_SIN, AA4, DENOM, REF_CX, REF_CY, REF_COS, REF_SIN = range(10)
RS, RR = 10, 19   # source and reference attitude matrices, row-major
PARAMETERS = 28


@triton.jit
def _globe_map(x_ptr, y_ptr, params_ptr, constants_ptr, out_x, out_y, out_valid, out_gain, out_globe, out_spin,
               out_moved, plane, W: tl.constexpr, EXPLICIT: tl.constexpr, FIELD: tl.constexpr,
               TAPER: tl.constexpr, GAIN: tl.constexpr, GLOBE: tl.constexpr, PLACE: tl.constexpr, F32: tl.constexpr,
               BLOCK: tl.constexpr):
    """Rotating-globe map. The field mapping and the outputs are float64; the sphere intersection
    and its spin displacement run in float32 with F32 (backends.precision.GLOBE_MAP). With PLACE
    also each globe sample's spin displacement and the part of it the map applies (px)."""
    DT: tl.constexpr = tl.float32 if F32 else tl.float64
    # One row of programs per pose: its parameters are uniform scalar loads.
    pixel = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inside = pixel < plane
    i = tl.program_id(1).to(tl.int64) * plane + pixel
    p = params_ptr + tl.program_id(1) * 28
    ia = tl.load(constants_ptr + 0).to(DT)
    ic = tl.load(constants_ptr + 1).to(DT)
    a2 = tl.load(constants_ptr + 2).to(DT)
    c2 = tl.load(constants_ptr + 3).to(DT)
    taper = tl.load(constants_ptr + 4)
    if EXPLICIT:
        x = tl.load(x_ptr + i, inside, other=0.).to(tl.float64)
        y = tl.load(y_ptr + i, inside, other=0.).to(tl.float64)
    else:
        x = (pixel % W).to(tl.float64) + .5
        y = (pixel // W).to(tl.float64) + .5
    sx = x - tl.load(p + 0)
    sy = tl.load(p + 1) - y
    if FIELD:
        c = tl.load(p + 2)
        s = tl.load(p + 3)
        sx, sy = c * sx - s * sy, s * sx + c * sy
    gx = sx.to(DT)
    gy = sy.to(DT)
    # The ray's entry into the ellipsoid stays float64: near the limb the ray grazes it
    # and the root of a near-zero discriminant would amplify float32 rounding.
    ia64 = tl.load(constants_ptr + 0)
    ic64 = tl.load(constants_ptr + 1)
    r00 = tl.load(p + 10)
    r01 = tl.load(p + 11)
    r02 = tl.load(p + 12)
    r10 = tl.load(p + 13)
    r11 = tl.load(p + 14)
    r12 = tl.load(p + 15)
    r20 = tl.load(p + 16)
    r21 = tl.load(p + 17)
    r22 = tl.load(p + 18)
    q0 = r00 * sx + r10 * sy
    q1 = r01 * sx + r11 * sy
    q2 = r02 * sx + r12 * sy
    bb = 2 * ((q0 * r20 + q1 * r21) * ia64 + q2 * r22 * ic64)
    cc = (q0 * q0 + q1 * q1) * ia64 + q2 * q2 * ic64 - 1
    disc = bb * bb - tl.load(p + 4) * cc
    hit = disc >= 0
    t = tl.where(hit, (-bb + tl.sqrt(tl.maximum(disc, 0.))) / tl.load(p + 5), float('nan'))
    xb = (q0 + t * r20).to(DT)
    yb = (q1 + t * r21).to(DT)
    zb = (q2 + t * r22).to(DT)
    r20 = r20.to(DT)
    r21 = r21.to(DT)
    r22 = r22.to(DT)
    t = t.to(DT)
    xba = xb * ia
    yba = yb * ia
    zbc = zb * ic
    nz = r20 * xba + r21 * yba + r22 * zbc
    mu_src = nz / tl.maximum(tl.sqrt(xba * xba + yba * yba + zbc * zbc), 1e-30)
    on_globe = hit & (t == t) & (tl.abs(t) < float('inf')) & (nz >= -1e-12)
    # Radial projection onto the ellipsoid (the CPU longitude/latitude round trip).
    scale = tl.where(on_globe, tl.sqrt((xb * xb + yb * yb) / a2 + zb * zb / c2), float('nan'))
    xb = xb / scale
    yb = yb / scale
    zb = zb / scale
    rx = tl.load(p + 19).to(DT) * xb + tl.load(p + 20).to(DT) * yb \
        + tl.load(p + 21).to(DT) * zb
    ry = tl.load(p + 22).to(DT) * xb + tl.load(p + 23).to(DT) * yb \
        + tl.load(p + 24).to(DT) * zb
    xba2 = xb * ia
    yba2 = yb * ia
    zbc2 = zb * ic
    nz = tl.load(p + 25).to(DT) * xba2 + tl.load(p + 26).to(DT) * yba2 \
        + tl.load(p + 27).to(DT) * zbc2
    nlen = tl.maximum(tl.sqrt(xba2 * xba2 + yba2 * yba2 + zbc2 * zbc2), 1e-30)
    mu_ref = nz / nlen
    visible = (rx == rx) & (tl.abs(rx) < float('inf')) & (mu_ref >= -1e-12)
    # The spin displacement in sky coordinates: small, so float32 keeps it to ~1e-5 px.
    dx = rx - gx
    dy = ry - gy
    if FIELD:
        c = tl.load(p + 8)
        s = tl.load(p + 9)
        dx, dy = c.to(DT) * dx - s.to(DT) * dy, s.to(DT) * dx + c.to(DT) * dy
        sx, sy = c * sx - s * sy, s * sx + c * sy
    use = on_globe & visible
    cx = tl.load(p + 6)
    cy = tl.load(p + 7)
    if GAIN:
        # Limb-darkening compensation (geometry.limb): (mu_ref / mu_src) ** power, mu clamped at the floor.
        power = tl.load(constants_ptr + 5).to(DT)
        floor = tl.load(constants_ptr + 6).to(DT)
        ratio = libdevice.pow(tl.maximum(tl.where(use, mu_ref, 1.), floor)
                              / tl.maximum(tl.where(use, mu_src, 1.), floor), power)
    if TAPER:
        taper = taper.to(DT)
        u = tl.minimum(tl.maximum(tl.where(use, mu_src, 0.) / taper, 0.), 1.)
        u = u * u
        blend = u * u * (3. - 2. * u)
        u = tl.minimum(tl.maximum(tl.where(use, mu_ref, 0.) / taper, 0.), 1.)
        u = u * u
        blend = blend * (u * u * (3. - 2. * u))
        ox = sx + cx + (blend * tl.where(blend > 0, dx, 0.)).to(tl.float64)
        oy = cy - sy - (blend * tl.where(blend > 0, dy, 0.)).to(tl.float64)
        valid = (ox == ox) & (oy == oy) & (tl.abs(ox) < float('inf')) & (tl.abs(oy) < float('inf'))
        if GAIN:
            tl.store(out_gain + i, (1. + blend * tl.where(blend > 0, ratio - 1., 0.)).to(tl.float64), inside)
        if PLACE:
            spin = tl.where(use, tl.sqrt(dx * dx + dy * dy), 0.).to(tl.float64)
            tl.store(out_spin + i, spin, inside)
            tl.store(out_moved + i, blend.to(tl.float64) * spin, inside)
    else:
        ox = tl.where(use, sx + dx.to(tl.float64), sx) + cx
        oy = cy - tl.where(use, sy + dy.to(tl.float64), sy)
        valid = (ox == ox) & (oy == oy) & (tl.abs(ox) < float('inf')) & (tl.abs(oy) < float('inf')) \
            & (~on_globe | visible)
        if GAIN:
            tl.store(out_gain + i, tl.where(use, ratio, 1.).to(tl.float64), inside)
        if PLACE:
            spin = tl.where(use, tl.sqrt(dx * dx + dy * dy), 0.).to(tl.float64)
            tl.store(out_spin + i, spin, inside)
            tl.store(out_moved + i, spin, inside)
    tl.store(out_x + i, ox, inside)
    tl.store(out_y + i, oy, inside)
    tl.store(out_valid + i, valid.to(tl.int8), inside)
    if GLOBE:
        tl.store(out_globe + i, on_globe.to(tl.int8), inside)


def globe_map(params, shape, globe, *, x=None, y=None, field=True, limb_taper=None, ld_power=None, dtype=None,
              source_globe=False, placement=False, constants=None):
    """Rotating-globe mapping for B poses (``params`` is (B, PARAMETERS)): x, y, valid of (B, h, w).

    With ``ld_power`` also each sample's limb-darkening gain (geometry.limb). The sphere
    intersection runs in ``dtype`` (default ``backends.precision.GLOBE_MAP``, for depositing
    samples; rendered predictions pass float64); coordinates stay float64. With
    ``placement`` also each globe sample's spin displacement and the part of it applied
    (px; see geometry.limb.placement_weight). With ``source_globe`` also the visible
    near-side globe pixels at each source pose.
    """
    from planetrecon.backends import precision
    from planetrecon.geometry.limb import LD_MU_FLOOR
    h, w = shape
    n = params.shape[0]
    out_x = torch.empty((n, h, w), device=params.device, dtype=torch.float64)
    out_y, out_valid = torch.empty_like(out_x), torch.empty((n, h, w), device=params.device, dtype=torch.int8)
    out_gain = torch.empty_like(out_x) if ld_power is not None else out_x
    out_globe = torch.empty_like(out_valid) if source_globe else out_valid
    out_spin, out_moved = (torch.empty_like(out_x), torch.empty_like(out_x)) if placement else (out_x, out_x)
    explicit = x is not None
    if explicit:
        x, y = x.expand(n, h, w).contiguous(), y.expand(n, h, w).contiguous()
    block = 256
    if constants is None:
        a, c = globe.equatorial_radius_px, globe.polar_radius_px
        # Float scalars would reach the kernel as fp32; constants travel as float64.
        constants = torch.tensor([1 / (a * a), 1 / (c * c), a * a, c * c, 1. if limb_taper is None else float(limb_taper),
                                  0. if ld_power is None else float(ld_power), LD_MU_FLOOR],
                                 device=params.device, dtype=torch.float64)
    _globe_map[(triton.cdiv(h * w, block), n)](
        x if explicit else out_x, y if explicit else out_y, params.contiguous(), constants, out_x, out_y, out_valid,
        out_gain, out_globe, out_spin, out_moved, h * w, W=w, EXPLICIT=explicit, FIELD=field,
        TAPER=limb_taper is not None, GAIN=ld_power is not None, GLOBE=source_globe, PLACE=placement,
        F32=(dtype or precision.GLOBE_MAP) == torch.float32, BLOCK=block, enable_fp_fusion=False)
    out = (out_x, out_y, out_valid.view(torch.bool)) + ((out_gain,) if ld_power is not None else ())
    out = out + ((out_spin, out_moved) if placement else ())
    return out + ((out_globe.view(torch.bool),) if source_globe else ())


@triton.jit
def _smoothstep(u):
    u = tl.minimum(tl.maximum(u, 0.), 1.)
    return u * u * (3. - 2. * u)


@triton.jit
def _saturn_extras(x_ptr, y_ptr, in_x, in_y, in_gain, out_x, out_y, out_gain, in_spin, in_moved, out_spin,
                   out_moved, out_held, out_ring, params_ptr, constants_ptr, plane, W: tl.constexpr, EXPLICIT: tl.constexpr,
                   FIELD: tl.constexpr, FRONT: tl.constexpr, MOTION: tl.constexpr, GAIN: tl.constexpr,
                   PLACE: tl.constexpr, CLEARANCE: tl.constexpr, BLOCK: tl.constexpr):
    """Saturn's additions to the globe map (TorchSaturnWarp.front_ring, ring_motion), fused.

    The near ring over the globe returns to field alignment; ring points then turn with
    the planet, faded by ``ring_motion_weight``. Same arithmetic as the torch versions.
    With PLACE (and FRONT) the globe's spin displacement and its applied part follow:
    the ring alignment keeps ``keep`` of the applied part (the rest is held beside the
    ring), and ring light inside the near ring's edges is not globe light.
    """
    pixel = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inside = pixel < plane
    i = tl.program_id(1).to(tl.int64) * plane + pixel
    p = params_ptr + tl.program_id(1) * 15
    if EXPLICIT:
        x = tl.load(x_ptr + i, inside, other=0.)
        y = tl.load(y_ptr + i, inside, other=0.)
    else:
        x = (pixel % W).to(tl.float64) + .5
        y = (pixel // W).to(tl.float64) + .5
    ox = tl.load(in_x + i, inside, other=0.)
    oy = tl.load(in_y + i, inside, other=0.)
    sx = x - tl.load(p + 0)
    sy = tl.load(p + 1) - y
    if FIELD:
        c = tl.load(p + 2)
        s = tl.load(p + 3)
        ux = c * sx - s * sy
        uy = s * sx + c * sy
    else:
        ux = sx
        uy = sy
    # Ring-plane body coordinates of the field-free sky offset.
    px = tl.load(constants_ptr + 6)
    py = tl.load(constants_ptr + 7)
    z = px * ux + py * uy
    xb = tl.load(constants_ptr + 0) * ux + tl.load(constants_ptr + 1) * uy + tl.load(constants_ptr + 2) * z
    yb = tl.load(constants_ptr + 3) * ux + tl.load(constants_ptr + 4) * uy + tl.load(constants_ptr + 5) * z
    r2 = xb * xb + yb * yb
    r = tl.sqrt(r2)
    inner = tl.load(constants_ptr + 8)
    outer = tl.load(constants_ptr + 9)
    if FRONT:
        c = tl.load(p + 4)
        s = tl.load(p + 5)
        fx = c * sx - s * sy + tl.load(p + 6)
        fy = tl.load(p + 7) - (s * sx + c * sy)
        beyond = (tl.maximum(inner - r, 0.) + tl.maximum(r - outer, 0.)) * tl.load(constants_ptr + 10)
        lo = tl.load(constants_ptr + 18)
        hi = tl.load(constants_ptr + 19)
        cover = (1. - _smoothstep((beyond - lo) / (hi - lo))) * (z >= 0).to(tl.float64)
        # Held only where the applied spin would carry ring light across the ring's edges.
        dsx = ox - fx
        dsy = fy - oy
        if FIELD:
            c = tl.load(p + 8)
            s = tl.load(p + 9)
            rx = c * dsx + s * dsy
            dsy = c * dsy - s * dsx
            dsx = rx
        dxb = ((tl.load(constants_ptr + 0) + tl.load(constants_ptr + 2) * px) * dsx
               + (tl.load(constants_ptr + 1) + tl.load(constants_ptr + 2) * py) * dsy)
        dyb = ((tl.load(constants_ptr + 3) + tl.load(constants_ptr + 5) * px) * dsx
               + (tl.load(constants_ptr + 4) + tl.load(constants_ptr + 5) * py) * dsy)
        cross = tl.abs(xb * dxb + yb * dyb) / tl.maximum(r, 1.) * tl.load(constants_ptr + 10)
        lo = tl.load(constants_ptr + 26)
        hi = tl.load(constants_ptr + 27)
        cover = cover * _smoothstep((cross - lo) / (hi - lo))
        keep = 1. - cover
        near = tl.minimum(r - inner, outer - r) * tl.load(constants_ptr + 10)
        ring_in = _smoothstep(near / tl.load(constants_ptr + 25)) * (z >= 0).to(tl.float64)
        globe = 1. - ring_in
        if GAIN:
            tl.store(out_gain + i, 1. + globe * keep * (tl.load(in_gain + i, inside, other=1.) - 1.), inside)
        if PLACE:
            applied = globe * tl.load(in_moved + i, inside, other=0.)
            tl.store(out_spin + i, globe * tl.load(in_spin + i, inside, other=0.), inside)
            tl.store(out_moved + i, keep * applied, inside)
            tl.store(out_held + i, cover * applied, inside)
            tl.store(out_ring + i, ring_in, inside)
        ox = fx + keep * (ox - fx)
        oy = fy + keep * (oy - fy)
    elif GAIN:
        tl.store(out_gain + i, tl.load(in_gain + i, inside, other=1.), inside)
    if MOTION:
        lo = tl.load(constants_ptr + 20)
        hi = tl.load(constants_ptr + 21)
        weight = (_smoothstep((r - (inner - hi)) / (hi - lo)) * _smoothstep((outer + hi - r) / (hi - lo)))
        lo = tl.load(constants_ptr + 22)
        hi = tl.load(constants_ptr + 23)
        span = tl.maximum(tl.load(constants_ptr + 24) * tl.load(p + 10) * r, hi - lo)
        radius = tl.load(constants_ptr + 11)
        for k in tl.static_range(CLEARANCE):
            along = xb * tl.load(constants_ptr + 12 + 3 * k) + yb * tl.load(constants_ptr + 13 + 3 * k)
            clear = tl.sqrt(tl.maximum(r2 - along * along, 0.)) - radius
            sunward = tl.load(constants_ptr + 14 + 3 * k)
            clear = clear + tl.where(sunward != 0., (along >= 0).to(tl.float64) * 1e9, 0.)
            weight = weight * _smoothstep((clear - lo) / span)
        rx = tl.load(p + 11) * ux + tl.load(p + 12) * uy
        ry = tl.load(p + 13) * ux + tl.load(p + 14) * uy
        if FIELD:
            c = tl.load(p + 8)
            s = tl.load(p + 9)
            rx, ry = c * rx - s * ry, s * rx + c * ry
        ox = ox + weight * rx
        oy = oy - weight * ry
    tl.store(out_x + i, ox, inside)
    tl.store(out_y + i, oy, inside)


def saturn_extras(params, constants, out_x, out_y, gain, *, x=None, y=None, field, front, motion, clearance,
                  placement=None):
    """Apply ``_saturn_extras`` to mapped (B, h, w) coordinates; returns new x, y, gain,
    ``placement`` (the globe map's (spin, moved) pair, then with the held part when the
    near ring applies, or None), and ``ring`` (front_ring_inside when placement & front, else None)."""
    n, h, w = out_x.shape
    new_x, new_y = torch.empty_like(out_x), torch.empty_like(out_y)
    new_gain = torch.empty_like(gain) if gain is not None else new_x
    place = placement is not None and front
    spin, moved = (placement[0].contiguous(), placement[1].contiguous()) if place else (new_x, new_x)
    new_spin, new_moved, new_held, new_ring = (
        (torch.empty_like(spin), torch.empty_like(moved), torch.empty_like(moved), torch.empty_like(moved))
        if place else (new_x, new_x, new_x, new_x)
    )
    explicit = x is not None
    if explicit:
        x, y = x.expand(n, h, w).contiguous(), y.expand(n, h, w).contiguous()
    block = 256
    _saturn_extras[(triton.cdiv(h * w, block), n)](
        x if explicit else out_x, y if explicit else out_y, out_x.contiguous(), out_y.contiguous(),
        gain.contiguous() if gain is not None else out_x, new_x, new_y, new_gain, spin, moved, new_spin, new_moved,
        new_held, new_ring, params, constants, h * w, W=w, EXPLICIT=explicit, FIELD=field, FRONT=front, MOTION=motion,
        GAIN=gain is not None, PLACE=place, CLEARANCE=clearance, BLOCK=block, enable_fp_fusion=False)
    return (new_x, new_y, (new_gain if gain is not None else None),
            (new_spin, new_moved, new_held) if place else placement,
            new_ring if place else None)


@triton.jit
def _clamped_bilinear(field, x, y, H: tl.constexpr, W: tl.constexpr, mask):
    """Order-one sample of one plane with edge clamping (map_coordinates mode 'nearest')."""
    x = tl.minimum(tl.maximum(x, 0.), W - 1.)
    y = tl.minimum(tl.maximum(y, 0.), H - 1.)
    x0 = libdevice.floor(x)
    y0 = libdevice.floor(y)
    fx = x - x0
    fy = y - y0
    ix = x0.to(tl.int64)
    iy = y0.to(tl.int64)
    ix1 = tl.minimum(ix + 1, W - 1)
    iy1 = tl.minimum(iy + 1, H - 1)
    f00 = tl.load(field + iy * W + ix, mask, other=0.)
    f01 = tl.load(field + iy * W + ix1, mask, other=0.)
    f10 = tl.load(field + iy1 * W + ix, mask, other=0.)
    f11 = tl.load(field + iy1 * W + ix1, mask, other=0.)
    return (1. - fy) * ((1. - fx) * f00 + fx * f01) + fy * ((1. - fx) * f10 + fx * f11)


@triton.jit
def _invert(field_ptr, qx_ptr, qy_ptr, error_ptr, plane, H: tl.constexpr, W: tl.constexpr,
            STEPS: tl.constexpr, BLOCK: tl.constexpr):
    pixel = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inside = pixel < plane
    frame = tl.program_id(1).to(tl.int64)
    i = frame * plane + pixel
    dtype = field_ptr.dtype.element_ty
    y_i = pixel // W
    x_i = pixel - y_i * W
    x = x_i.to(dtype)
    y = y_i.to(dtype)
    ux = field_ptr + frame * (2 * plane)
    uy = ux + plane
    qx = x
    qy = y
    for _ in tl.static_range(STEPS):
        dx = _clamped_bilinear(ux, qx, qy, H, W, inside)
        dy = _clamped_bilinear(uy, qx, qy, H, W, inside)
        qx = x - dx
        qy = y - dy
    dx = _clamped_bilinear(ux, qx, qy, H, W, inside)
    dy = _clamped_bilinear(uy, qx, qy, H, W, inside)
    ex = tl.abs(qx + dx - x)
    ey = tl.abs(qy + dy - y)
    # Hardware min/max drop NaN: any non-finite residual must still fail the guard.
    finite = (ex == ex) & (ey == ey) & (ex < float('inf')) & (ey < float('inf'))
    error = tl.where(finite, tl.maximum(ex, ey), float('inf'))
    tl.store(qx_ptr + i, qx, inside)
    tl.store(qy_ptr + i, qy, inside)
    tl.store(error_ptr + i, error, inside)


def invert(field, steps=8):
    """Fixed-point inverse of pull fields (B, 2, h, w) in their precision: positions qx, qy and residuals."""
    n, _, h, w = field.shape
    field = field.contiguous()
    qx = torch.empty((n, h, w), device=field.device, dtype=field.dtype)
    qy, error = torch.empty_like(qx), torch.empty_like(qx)
    plane, block = h * w, 256
    _invert[(triton.cdiv(plane, block), n)](field, qx, qy, error, plane, H=h, W=w, STEPS=steps, BLOCK=block,
                                            enable_fp_fusion=False)
    return qx, qy, error
