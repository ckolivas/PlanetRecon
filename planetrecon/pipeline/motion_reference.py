"""Deterministic motion anchors and bounded reference pools in capture time."""
from dataclasses import replace

import numpy as np

from planetrecon.geometry.pose import source_times_s


def motion_reference_plan(source, config, selection=None):
    """Use screened frames before the optional stack-count/quality cutoff.

    Keeping this pool independent of that cutoff gives geometry discovery and
    stacking the same detector origin, even when the sharpest frames occur late.
    Only the template uses this pool; accumulation still uses the chosen mask.
    """
    times, origin = source_times_s(source, cadence_s=config.cadence_s)
    accepted = (np.ones(len(times), dtype=bool) if selection is None
                else np.asarray(selection.accepted, dtype=bool))
    quality = (np.ones(len(times)) if selection is None
               else np.asarray(selection.measurements[:, 0]))
    ranges = getattr(source, 'member_ranges', None)
    if ranges is None:
        return _plan(times, origin, accepted, quality, config, 0)
    # A capture set: the member holding a manual anchor, else the member nearest the
    # set's middle, planned exactly as that capture alone (so its own preprocessing
    # geometry and the set's share one anchor). The output epoch stays the set's.
    ranges = ranges()
    middle = float((times[0] + times[-1]) / 2.)
    if config.reference_index != 0:
        member = next(k for k, (lo, hi) in enumerate(ranges) if lo <= config.reference_index < hi)
    else:
        def distance(k):
            lo, hi = ranges[k]
            return max(times[lo] - middle, middle - times[hi-1], 0.)
        usable = [k for k, (lo, hi) in enumerate(ranges) if accepted[lo:hi].any()]
        if not usable:
            raise ValueError('no usable frames remain for the motion reference')
        member = min(usable, key=lambda k: (distance(k), k))
    lo, hi = ranges[member]
    # The capture's own times, bit for bit: in the set's time base a frame equidistant from
    # the capture's midpoint could round to the other side and choose a different anchor.
    own, _ = source_times_s(source.members[member], cadence_s=config.cadence_s)
    plan = _plan(own, origin, accepted[lo:hi], quality[lo:hi], config, lo)
    shift = float(times[lo] - own[0])
    plan.update(anchor_time=plan['anchor_time'] + shift, target_time=plan['target_time'] + shift)
    plan.update(capture_set_member=member, set_target_time=middle,
                window=plan['window'].replace('capture', 'reference capture'))
    return plan


def _plan(times, origin, accepted, quality, config, offset):
    """The single-capture plan on frames ``offset ..`` (``times`` from the source start)."""
    eligible = np.flatnonzero(accepted)
    if not len(eligible):
        raise ValueError('no usable frames remain for the motion reference')
    if not np.isfinite(quality[eligible]).all():
        raise ValueError('motion reference quality must be finite')
    target = float((times[0] + times[-1]) / 2.)
    explicit = config.reference_index != 0
    if explicit:
        local = config.reference_index - offset
        if not 0 <= local < len(times) or local not in eligible:
            raise ValueError('selected reference frame was rejected by preprocessing')
        config = replace(config, reference_index=local)
        target = float(times[local])
    distance = np.abs(times[eligible] - target)
    nearest = eligible[np.lexsort((eligible, -quality[eligible], distance))]
    if config.motion_reference == 'best' and not explicit:
        pool = eligible
    else:
        pool = eligible[distance <= .1 * (times[-1] - times[0])]
        # Tiny clips and sparse screening still need four template observations.
        if len(pool) < min(4, len(eligible)):
            pool = nearest[:min(4, len(eligible))]
    if explicit:
        anchor = int(config.reference_index)
    elif config.motion_reference == 'best':
        anchor = int(pool[np.lexsort((pool, -quality[pool]))[0]])
    else:
        good = pool[quality[pool] >= np.median(quality[pool])]
        anchor = int(good[np.lexsort((good, -quality[good], np.abs(times[good]-target)))[0]])
    ranked = pool[np.lexsort((pool, np.abs(times[pool]-target), -quality[pool]))]
    return {
        'version': 1, 'policy': 'manual' if explicit else config.motion_reference,
        'anchor_index': anchor + offset, 'anchor_time': float(times[anchor]),
        'target_time': target, 'time_basis': 'frame index' if origin == 'inferred' else 'seconds from start',
        'template_candidates': (ranked[:64] + offset).tolist(),
        'pool': 'screened frames before optional stacking cutoff',
        'window': ('whole capture' if config.motion_reference == 'best' and not explicit else
                   'middle 20% of capture duration, expanded to four nearest screened frames if needed'
                   if not explicit else '20% of capture duration around manual anchor, expanded to four if needed'),
    }
