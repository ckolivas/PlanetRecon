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

## Stacking: each capture, then the derotated stacks

A set is stacked capture by capture. Each capture is stacked at its own midpoint, exactly as
when it is opened alone (its own centre from its own preprocessing, its own motion reference
frame and alignment-point template), with the set's settings and the frames best-frame
selection chose across the set. The planet's geometry (radius, flattening, pole, rings,
rates) is the set's, which preprocessing measures on the capture nearest the set's midpoint;
only each capture's centre is its own. The stacks are then combined on the **reference
capture's** grid (the capture whose stack is nearest the output epoch, by default the set's
midpoint):

1. **Registration.** Each stack is registered to the reference capture's stack by a shift
   and a turn (repositioning the camera can turn the planet slightly on the detector even
   on an equatorial mount), fitted by least squares after the planet's spin is applied.
   With Saturn's rings the fit uses only light that does not spin (the rings, the limb
   zone and the halo around the planet), since its bands barely pin a shift along them;
   a globe without rings uses the whole derotated planet. A field rotation between the
   captures' epochs is the fit's starting turn.
2. **Derotation.** Each output pixel takes the capture's light from where that point of
   the globe was at the capture's epoch, with limb darkening (L(mu) = mu^power, the
   reference capture's fitted power) moved with it.
3. **Limb and near ring.** A stack's limb, near ring and ring shadow are blurred over many
   pixels, and that blur stays with the sky, not the surface. So within 1.75 blurs of the
   limb and of the near ring a stack is used as captured, crossfading to derotated by
   3.75 blurs (limb) and 3.5 blurs (near ring). The blur is each stack's own: the second
   moment of its limb's edge profile where the limb is clear of the rings (6.9-7.0 px on
   the 2026-12-03 L3 stacks, so 12 px and 26 px). Near the limb, a derotated stack also
   takes its broad brightness (a Gaussian of 0.45 blurs) from its captured light, fading
   out between mu 0.6 and 0.9, so only finer texture moves there.
4. **Combination.** Every capture keeps one weight everywhere: its median sample weight
   (the stack's summed frame weights per pixel), divided by the brightness scale that
   matches its stack to the reference capture's (transparency differs between captures).
   The weight never changes from pixel to pixel, so neither does the mix of captures.

Within the zones of step 3 texture is not derotated. Saturn's spin moves it almost
along its bands, which are unaffected; a compact spot there smears along its band by
the spin between the captures (up to about 8 px at 26 px inside the limb and 11 px
beside the near ring at the disc centre over the 30-minute 2026-12-03 set).

Moving every frame of the set straight to its epoch, as sets were first stacked, put
frames up to 15 minutes of spin away beside the limb and the near ring, where the motion
model holds their light off its spin position. Dropping or holding those frames changed
the mix of captures within a few pixels, and sharpening drew it as an arc inside the
limb and a striped box where the near ring crosses the globe (2026-12-03 L3 set, five
6-minute captures). Combining the stacks with full-weight captures and value crossfades,
those structures fell from 0.5-1.4% of the peak (averaged along the limb and the ring
after sharpening) to the 0.15-0.25% noise of that measure; a modelled limb blur fitted
the stacks poorly, and tapering the spin towards the limb squeezed the limb's blur into
an arc of its own.

Moons are stacked by each capture on its own positions. Each capture's moon windows are
left out of the combination and moved, with their drift, to the moons' positions at the
output epoch, where the captures that stacked them are combined with their weights.

Provenance `geometry.capture_set` records the method, the zones and, per capture: its
epoch and offset from the output epoch, frames, weight, brightness scale, shift, turn
(`orientation_offset_deg`), correlation with the reference stack, blur and zone widths,
and its stack quality and warnings. A warning every capture gives is reported once;
the others are prefixed with the capture's name. Results also record every member
capture's file identity.

A cancelled set keeps the captures it finished: with a state checkpoint, each finished
capture's stack is saved, and resuming starts at the next capture (the capture in
progress is stacked again). Checkpoints bind every member's contents.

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
- Captures should be of the same filter: each capture's stack is scaled to the
  reference capture's brightness, which corrects transparency, not a filter change.
- Moons are stacked on their own positions across the set (docs/moons.md); a set of 10
  minutes or more fits each moon's orbital drift with a quadratic.
