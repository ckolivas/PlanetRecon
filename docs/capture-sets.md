# Capture sets: several captures derotated into one stack

A planet is often captured as a run of short videos: a few minutes each, with
refocusing, recentring or a filter change between them. Derotation lets frames far
apart in time stack together, so successive captures of the same target can be
stacked as one: the frames of every capture are moved to one output epoch by the
motion model (Saturn, Surface, Surface + field or Field) and accumulated together.

## Making a set

- **GUI:** select two or more captures in **Open capture**. They open as one
  capture set, written beside the first capture as
  `<capture name at the set midpoint>.planetrecon-set` (for example
  `2026-11-24-1103_1-CK-L3-Sat.planetrecon-set` for five captures from 10:50 to
  11:16). Opening the same captures again reuses that file. A set file can also be
  opened (or batched) directly.
- **Command line:** `python3 -m planetrecon capture-set A.ser B.ser C.ser [--out FILE]`
  writes the set file; `preprocess --path` and `stack --path` then take it like a
  capture.

The set file is a small JSON list of the member captures (relative names when beside
or below it). The members are ordered by their first recorded frame time. They must
match in frame size, colour mode, bit depth and units, record frame times on the same
clock (SER timestamps), and must not overlap in time. Output names follow the set's
midpoint, or the chosen output epoch, as for a single capture.

## Preprocessing

Each capture keeps its own preprocessing cache beside it, exactly as when it is
opened alone: a set reuses a matching cache and preprocesses only captures without
one. Each capture is screened against its own statistics (seeing and transparency
differ between captures). The set's own cache, beside the set file, holds the merged
screening, the digests of the member caches it came from, and a geometry estimate.
It becomes stale when any member capture is preprocessed again.

Best-frame selection (**Best frames %**) ranks all the set's screened frames together,
so a capture with poorer seeing contributes fewer frames.

## The reference capture

Geometry is estimated on the **reference capture**: the capture nearest the set's
midpoint (or holding a manual reference frame). Its motion reference frame, centre,
radius, rings, pole and field rate are found exactly as when that capture is
processed alone, so its own preprocessing and the set agree. The alignment-point
template is built from the reference capture's best frames. The output epoch is the
set's midpoint unless another is chosen.

## Matching each capture's orientation

Repositioning the camera between captures can turn the planet slightly on the
detector even on an equatorial mount, where there is no field rotation. In the
2026-11-24 Saturn L3 captures the last two are turned about 0.63° from the first
three: 2.3 px at the ring ansae, which smears the rings and limb if ignored.

Before stacking, each capture's **base orientation** is measured once against the
reference capture and added to its frames' field angles, so the motion model, drift
tracking, alignment points and accumulation all see one consistent sky:

1. In six windows spread over each capture (the reference capture included), the
   best 32 screened frames within 60 s are registered by translation and averaged.
2. One reference image, the same kind of average around the motion reference frame,
   is predicted at each window's time by the motion model (spin, rings and any known
   field rotation), so only the base orientation and a translation remain.
3. The turn and translation are fitted by maximising the normalised correlation over
   the planet and rings (cubic interpolation, the model's own field-rotation
   convention), after a coarse ±10° search in 0.5° steps.
4. A capture's offset is its median window turn less the reference capture's median,
   so the reference image's own error cancels. The window spread (robust standard
   deviation, typically 0.03–0.05° on these captures) is reported with each offset.

Image scale is not fitted: refocusing changes it by less than seeing and noise allow
measuring (about 0.1% on these captures, with inconsistent sign). Translation needs
no offset: drift tracking already follows each frame. Saturn ring tracking uses the
reference rings turned to each capture's orientation; with Surface derotation the
globe model applies the turned field angles. A capture that does not correlate with
the reference capture (below 0.9), or turned to the edge of the search, stops the run;
a turn above 3° is warned about, in case the camera was rotated deliberately.

Provenance `geometry.capture_set` records, per capture: its frames, the offset, each
window's epoch, turn, translation and correlation (with the correlation at the same
shift without the turn), and the spread. Results also record every member capture's
file identity, and checkpoints bind every member's contents.

On the 2026-11-24 Saturn L3 captures (every 25th frame), the offsets were +0.068°,
+0.044°, 0 (reference, 11:02:6), +0.642° and +0.614°, each from six windows with a
spread of 0.030–0.047°; measuring them took 31 s on 32 threads.

## Frames that cannot be tracked

A long set is more likely to contain corrupt frames. The first 2026-11-24 L3 capture
ends with frames whose ring ansae are cut off by a hard vertical edge; screening
rejects nearly all of them, but a few partly cut frames pass and their camera drift
cannot be resolved. Tracking failures are not uncommon, so such frames are rejected
and reported (`unresolved_tracking` in provenance, with their indices, and a warning)
however many there are. A geometry estimation sample (the first, middle and last
accepted frames and the reference frame) is treated the same way; only when no sample
besides the reference frame can be tracked does the run stop, since the geometry
itself is then in doubt.

## Limits

- A set needs a motion model; **Motion model None** refuses it (Field with a field
  rate of 0 stacks a still target with orientation matching).
- Captures should be of the same filter: frames are summed as recorded, and the
  stacked brightness is a frame-weighted mean of the captures.
- Moons are stacked on their own positions across the set (docs/moons.md); a set of 10
  minutes or more fits each moon's orbital drift with a quadratic.
