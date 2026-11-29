"""Alignment points combined with a motion model: the derotated reference.

The reference is a mean of many frames predicted into the anchor geometry by
the model, refined once with alignment points. Frames are then matched in
their own detector coordinates against that reference predicted at each frame
time (motion_local.local_coordinates), so the measured seeing field is smooth
and needs no composition through the model's limb discontinuities.
"""
import numpy as np
from planetrecon.pipeline.local_align import pull


def calibrate_motion_points(matcher, indices, read_aligned, read_group=None, group=1):
    """``AlignmentPoints.calibrate`` on anchor-geometry frames (already aligned: no global shift).

    With ``read_group`` (device planes), frames are read ``group`` at a time
    and the matcher must correlate on the device.
    """
    from planetrecon.pipeline.ap_align import CALIBRATION_FRAMES
    indices = np.asarray(indices)
    if len(indices) > CALIBRATION_FRAMES:
        indices = indices[np.linspace(0, len(indices) - 1, CALIBRATION_FRAMES).round().astype(int)]

    def aligned():
        if read_group is None:
            yield from (read_aligned(int(index)) for index in indices)
            return
        for begin in range(0, len(indices), max(1, group)):
            yield from read_group([int(i) for i in indices[begin:begin + max(1, group)]])
    matcher.calibrate((a[0], (0., 0.)) for a in aligned() if a is not None)


def refine_motion_template(template, indices, read_aligned, *, size, use_cuda=False, should_cancel=None,
                           progress=None, read_group=None, group=1):
    """Average the anchor-geometry frames again after alignment points align them to ``template``.

    ``read_group`` reads several indices at once (device planes); frames are
    then matched and pulled ``group`` at a time.
    """
    from planetrecon.pipeline.ap_align import AlignmentPoints
    matcher = AlignmentPoints(template, size=size, use_cuda=use_cuda, should_cancel=should_cancel)
    if len(matcher.centres):
        calibrate_motion_points(matcher, indices, read_aligned, read_group if use_cuda else None, group)
    if use_cuda and len(matcher.centres) and read_group is not None:
        return _refine_groups(template, matcher, indices, read_group, group, should_cancel, progress)
    if use_cuda and len(matcher.centres):
        return _refine_on_device(template, matcher, indices, read_aligned, should_cancel, progress)
    total = np.zeros_like(template)
    weight = np.zeros_like(template)
    for step, index in enumerate(indices, 1):
        if should_cancel is not None and should_cancel():
            raise InterruptedError('cancelled while refining the motion alignment reference')
        if progress is not None:
            progress(step)
        aligned = read_aligned(int(index))
        if aligned is None:
            continue
        image, support = aligned
        field = matcher.displacement(image, (0., 0.)) if len(matcher.centres) else (0., 0.)
        # Rendered planes are already weighted by their bilinear support.
        pulled = pull(np.stack((image, support), axis=-1), field)
        total += pulled[..., 0]
        weight += pulled[..., 1]
    refined = np.divide(total, weight, out=template.copy(), where=weight > 1e-12)
    return refined, weight >= 4. - 1e-9


def _refine_on_device(template, matcher, indices, read_aligned, should_cancel, progress):
    """Same refinement with fields and resampling kept on the GPU."""
    import torch
    from planetrecon.backends.torch_ap import sample
    h, w = template.shape
    yy, xx = torch.meshgrid(torch.arange(h, device='cuda:0', dtype=torch.float64),
                            torch.arange(w, device='cuda:0', dtype=torch.float64), indexing='ij')
    total = torch.zeros((h, w), device='cuda:0', dtype=torch.float64)
    weight = torch.zeros_like(total)
    for step, index in enumerate(indices, 1):
        if should_cancel is not None and should_cancel():
            raise InterruptedError('cancelled while refining the motion alignment reference')
        if progress is not None:
            progress(step)
        aligned = read_aligned(int(index))
        if aligned is None:
            continue
        image, support = (torch.as_tensor(a, device='cuda:0', dtype=torch.float64) for a in aligned)
        field = matcher.displacement_tensor(image, (0., 0.))
        pulled = sample(torch.stack((image, support), 0), yy + field[1], xx + field[0])
        total.add_(pulled[0])
        weight.add_(pulled[1])
    total, weight = total.cpu().numpy(), weight.cpu().numpy()
    refined = np.divide(total, weight, out=template.copy(), where=weight > 1e-12)
    return refined, weight >= 4. - 1e-9


def _refine_groups(template, matcher, indices, read_group, group, should_cancel, progress):
    """Device refinement with frames matched and pulled together."""
    import torch
    from planetrecon.backends.torch_ap import PointGrid, gaussian_proxy, sample_frames
    grid = PointGrid(template.shape, matcher.size, search=matcher.search)
    grid.set_trust(matcher.trust_map())
    points = templates = None
    total = torch.zeros(template.shape, device='cuda:0', dtype=torch.float64)
    weight = torch.zeros_like(total)
    for begin in range(0, len(indices), group):
        if should_cancel is not None and should_cancel():
            raise InterruptedError('cancelled while refining the motion alignment reference')
        part = indices[begin:begin + group]
        if progress is not None:
            progress(begin + len(part))
        aligned = [a for a in read_group([int(i) for i in part]) if a is not None]
        if not aligned:
            continue
        images = torch.stack([a[0] for a in aligned])
        supports = torch.stack([a[1] for a in aligned])
        if templates is None:
            # Matching runs in the precision of the planes read; sums stay float64.
            points, templates = grid.fixed(matcher, images.dtype)
        field, _ = grid.fixed_fields(gaussian_proxy(images), points, templates)
        pulled = sample_frames(torch.stack((images, supports), 1), field)
        total += pulled[:, 0].sum(0)
        weight += pulled[:, 1].sum(0)
    total, weight = total.cpu().numpy(), weight.cpu().numpy()
    refined = np.divide(total, weight, out=template.copy(), where=weight > 1e-12)
    return refined, weight >= 4. - 1e-9
