# Motion compensation in Stack

Stack now honours the Geometry tab's None, Field, Surface, Combined or Saturn
selection. It enables screening and AutoStakkert-style
[alignment points](alignment-points.md), which work with every motion model.
The former Run button, which honoured the local alignment toggle, is retired. Required geometry must be resolved or supplied; an unresolved
motion model is never silently replaced with ordinary stacking.

After preprocessing, the Image tab draws the motion the current Geometry
settings predict (toolbar **Predicted motion**, on by default), for checking
by eye before stacking: an amber curved arrow along a latitude of the visible
hemisphere shows which way surface features move, and a cyan arc outside the
disc shows which way the field turns when its rate is known. Directions come
from the stack's own globe and field models; a nearly edge-on view is drawn
tilted to at least 17 degrees so the arc stays curved. With a globe model
(Surface, Combined, Saturn) a green **N** arrow points from just beyond the limb
toward the projected north pole (through the reference field attitude), shorter
when the frame ends near the limb and on the disc when there is no room. The
arrows follow changes to the Geometry controls: **Flip pole** turns the N arrow
round, and with it the surface arrow. For Saturn, north is the end away from the
near ring when the Earth is south of the ring plane, and toward it when north.

The new **Automatic motion reference** choice defaults to **Good frames near
capture midpoint**. From the screened frames in the middle 20% of elapsed
capture time, it chooses the frame nearest the midpoint among the better half
by quality. Ties prefer quality, then frame index. If fewer than four screened
frames fall in that window, it expands to the four nearest available frames.
Without timestamps or supplied cadence, frame position determines the anchor;
physical rotation rates still require a real time scale.

The anchor fixes the geometry origin, so changing the optional stack
percentage/quality cutoff does not move it. The alignment-point reference
averages up to 3000 of the best selected frames, motion-aligned into the
anchor's geometry (the best screened frames when fewer than four are
selected). Those reference observations do not add extra contributions to the
output stack. The output itself is centred on the target's centre of brightness,
wherever the anchor had it, unless **Centre the target** is off (`docs/centring.md`).

**Best frames across capture** restores the previous automatic anchor policy.
A nonzero manual reference frame overrides the automatic anchor and centres
the reference window on that frame. As before, zero means automatic. With no
preprocessing measurements, midpoint selection uses proximity alone and the
best-frame option uses the first usable frame.

Geometry discovery uses the same anchor as stacking. The interface already
defaults the output epoch to the capture's temporal midpoint when timing is
known; manual output epochs are preserved. The anchor and output epoch need
not coincide: the geometric mapping accounts for that difference. Manually
supplied detector centres should describe the selected anchor. Existing caches
retain their quality measurements, but geometry measured at the old anchor is
marked for refresh. Motion checkpoint identity includes the reference pool
and policy, preventing continuation with incompatible sums.

At each observation time, the model predicts the averaged reference. Alignment
points measure residual seeing against that prediction, using only
fully observed reference/search footprints. The residual field is inverted and
composed with the geometric mapping before the original detector samples are
scattered once. Missing or unreliable AP measurements retain the model motion.
There is no added output filter. Motion stacking weights each output pixel by
time-varying maps (spin taper at the limbs, the near ring over the globe, ring
turning, alignment points, moons), so a pixel can average a different span of
the capture from its neighbour. Through changing haze that span's brightness
differs, and sharpening turned it into bands (2026-12-03 10:32 to 10:44, ±20%
transparency). Each frame is therefore divided by its transparency (disc
brightness above the median sky relative to the capture median, a running
median over 151 measured frames) and its weight multiplied by it: where every
frame is weighted alike the sums are as recorded, with no extra noise, and
elsewhere the weights no longer follow the haze. Captures without cached
brightness measurements are summed as recorded. Cached quality weights apply
to motion stacking too.

Surface, Combined and Saturn run projection, accumulation and alignment points
on CUDA. Field-only motion currently runs on CPU. The reference
prediction changes with each frame, so motion stacking does more work than the
fixed-reference ordinary stacker; this change makes no performance claim.

## Limb darkening, ring motion and field rotation

**Limb-darkening compensation.** A globe's brightness is its surface albedo
times limb darkening, which depends only on the emission cosine mu and so
stays fixed while the surface turns. Each globe sample moved from mu_src to
mu_ref is scaled by L(mu_ref) / L(mu_src) with L(mu) = mu^p (mu clamped at
0.2, where the limb is dominated by blur), as WinJUPOS applies when
derotating. Model predictions of a frame (drift tracking, alignment-point
references) apply the inverse; support channels are never scaled. p is fitted
per capture on the anchor frame over mu >= 0.5, with a separate brightness per
2-degree latitude band so belts do not bias it, excluding rings in front of the
globe and ring shadows (`limb_darkening_power` overrides it; 0 disables).
Without it the limb-darkening slope itself moves with the spin: when the stacked
frames are weighted away from the reference time (seeing improving late in a
capture), one limb gains a compressed, steeper edge that sharpening turns into
a bright rind, on the side set by the sign of that time offset. On synthetic
limb-darkened globes with only zonal belts and frames weighted late, the
compensation reduces the error where spin moves light 22x (Saturn) to 67x
(Surface), and the fit recovers p within 0.001.

**Limb taper (all globes).** Seeing blurs a globe's light several pixels
across its limb. A hard globe boundary split that blurred profile: light inside
moved with the spin, light outside stayed put. The moved part was dragged
inwards by up to R sin(delta) times the spin angle (delta is the angle in from
the limb), leaving a bright rind and an abrupt step at the model limb. Sharpening
turns that step into a thin dark arc, strongest at both ends of the equator where
spin moves light most. On the 2021-09-13 Jupiter capture (surface or surface +
field) it sat a few pixels inside both equatorial limbs. A globe centre biased
4.3 px along the equator by phase (see preprocessing) made it worse on one side.

Samples are now deposited with the spin displacement faded in by
smoothstep((mu/0.4)^2) at both the source and reference positions, the taper
Saturn already used (`limb.LIMB_TAPER_MU`). Light newly visible, about to be
hidden, or blurred across the limb keeps field alignment; the limb-darkening
gain fades the same way. Tracking predictions and alignment-point references keep
the exact map, which leaves newly visible longitudes unsupported. Tapering
predictions as well biased drift tracking by up to 0.5 px. On a synthetic blurred
limb-darkened sphere (spin 0.3 rad at the capture's ends), the mean error just
inside the equatorial limbs fell from +16 to -3 (interior RMS 0.49 either way).
On a 1-in-20 subsample of the Jupiter capture the arc is gone with and without
alignment points, matching a stack with zero spin. A narrower taper (mu 0.25)
left a faint arc. Within mu < 0.4 (the outer 8% of the radius), features are only
partly derotated: at most about 3 px of residual motion at the ends of a
10-minute Jupiter capture, where limb darkening and blur already dominate.

**Placement weight (long spans).** The limb taper, and Saturn's near ring over
the globe (which keeps ring alignment where spin would carry it across its
edges, with globe spin fading back in 1-4 px beyond them), hold some globe light
off its spin position. Within one
capture that is under a pixel or two. Capture sets are now stacked capture by capture
and the stacks derotated (docs/capture-sets.md); the set figures here are from when a
set's frames were moved straight to its epoch. A capture set spanning half an hour turns
Saturn about 9 degrees, about 14 px at the disc centre, so frames from its first
and last captures put that light up to 6 px from where it belongs at the limb and
14 px beside the ring. On the 2026-11-24 L3 set (five 6-minute captures) that
left an arc about 8 px inside the limb (mu 0.4, where the taper starts) and a box
of steps where the ring crosses the globe, both obvious after sharpening; each
capture alone was clean.

Each sample's weight now falls from 1 to 0 as the distance between its deposited
and spin positions grows from 0.5 to 1.5 px (`limb.PLACEMENT_PX`). The distance is
the spin displacement less the part the map applies; inside the near ring's
edges (fading over 2 px) the light is mostly ring, which ring alignment places
correctly, so it is not counted. Those bands then come from the frames nearest
the output epoch. Captures differ, though: seeing blurs each one's limb
differently. When a frame's weight switched within a pixel, the switch from one
mix of frames to another left a line of its own. So each frame's lost weight is
widened by 9 px and its edge smoothed by a 6 px Gaussian, and the blurred limb
just outside the disc comes from the same frames as the light just inside it.
Beside Saturn's near ring the held light's loss is widened by only 3 px and
smoothed by 2 px (`limb.RING_SPREAD_PX`), and the loss never extends into the
ring itself, which every frame places correctly.

With the limb's spread beside the ring too, and the hold fading in 3-9 px beyond
the ring's edges, a band about 40 px deep around the ring kept only the frames
nearest the epoch: about 36% of a single capture's weight, and about 8% of a
five-capture set's (no more data than one capture). Sharpened, the ring band of
the 2026-11-24 three-capture set was visibly noisier than a single capture's.
Narrowing the hold to 1-4 px and the spread beside the ring to 3 px / 2 px leaves
a strip of about 3 px each side of the ring's edges where far frames count less
(a five-capture set keeps at least 1.6 times a single capture's weight there),
and the ring's edges stay as sharp as a single capture's (the steepest gradient
across the ring's upper edge 0.050 against 0.050). With no hold at all every
frame is kept, but that edge is about 8% softer, in a single capture too.

On a 1-in-50 subsample of the set, the arc and steps went with a 1-3 px tolerance
and a 6 px / 3 px spread (2-5 px let them back), but light up to 1 px off still left
a faint ripple where the taper begins: the mean high-passed brightness at mu
0.32-0.36 was 0.5 per mille of the disc above the middle capture stacked alone.
A 0.5-1.5 px tolerance removed it but moved a ripple of the same size to mu
0.44-0.52, where the mix of frames changed; widening that change (9 px, 6 px
Gaussian) brought every mu band within 0.3 per mille of the single capture. The
bands are noisier, since fewer frames contribute. A capture of a few minutes
misplaces limb light by at most about 0.6 px, so its end frames lose at most a few
per cent near the limb; the bands beside Saturn's ring change more, where frames
more than about a minute from the epoch count less.

**Spin sense.** A positive surface rate is prograde: counterclockwise seen from
the north pole, so with north up the near side moves right in an unmirrored image
(`GlobeParams.sub_obs_lon`). It used to mean the reverse. A capture with north at
the bottom then matched its surface motion only with the pole set north-up, which
put Saturn's near ring on the wrong side of the disc: the 2026-11-24 L3 captures
(near ring below the disc, near-side moons moving left, north at the bottom) were
stacked with the ring in front treated as the hidden far half, leaving marks where
it crosses the limb. Discovery chooses the pole's end from the measured drift in
the corrected sense; cached estimates from before are converted when loaded (a
pole end chosen from the spin sense turns 180 degrees, and a signed rate measured
on the configured end changes sign). A disc's outline cannot tell its poles apart,
and Saturn's belts rarely show drift, so a Saturn capture's pole may still need
**Flip pole** in the Geometry tab: north is the end away from the near ring when the
Earth is south of the ring plane (negative viewing latitude), and toward it when
north.

**Ring motion (Saturn).** Ring material turns with the planet. Spokes form
near synchronous orbit and follow the planet's rotation: one tracked through
the sharpened stacks of 2026-10-14 (12:05-12:28 UT) moved at 0.561 degrees per
minute, against 0.563 for Saturn's rotation and 0.627 for orbital motion at its
radius. In a 6-minute capture such a spoke 40 degrees in from an ansa moves
about 6 px across the sky. The Saturn model turns the ring plane with the globe
(an exact affine map per frame, which carries uniform rings onto themselves).
Light fixed to the viewing or lighting geometry does not move: ring motion
fades in from 4 px clear of the globe's silhouette and its shadow on the rings,
and out from 4 to 12 px beyond the ring edges. Rings in front of the globe
follow the globe. Fading tangential motion across the silhouette compresses
the rings there by up to 1.5 x shift / fade length, so the clearance fade is
10 px or 6 times the frame's in-plane shift, whichever is longer. With a fixed
10 px fade, frames 3-6 minutes from the output epoch (ring shifts of 6-12 px)
folded the rings into a dark seam a few px outside both limb crossings, which
sharpening made obvious; the edge fades are radial, across the motion, and
compress nothing. Viewing-geometry ring asymmetries (the A ring's
azimuthal brightness pattern) are smooth enough that a few degrees of turn
does not affect them.

**On 2026-10-14 12:11.8 (Saturn L3, 6 minutes, 52382 frames,** alignment
points, Fourier weighting, output epoch at the capture midpoint, sharpened with
the same wavelet batch): the band-pass brightness just inside the left and
right limbs differed by -0.33 per mille of the globe with the earlier Saturn
model, -0.21 with limb-darkening compensation (fitted p = 0.52) and ring
motion, and -0.10 without a motion model. Stacked to an epoch at the capture
start instead (frames 0-6 minutes away), the earlier model's difference grew
to -2.34 and the compensated model's to -0.45. Ring motion showed no measurable
effect on the faint spoke: its depth was 1.50% (ring motion), 1.53% (rings held
still) and 1.76% (no motion model) against 0.5% profile noise. Preprocessing's
ring-axis slope from three samples, -1.4e-5 rad/s (formerly suggested as the
field rate), now fails the significance test and the field stays fixed.

**Field rotation.** The rotation estimated from sampled ring or field angles
(a least-squares slope; ring angles folded to one half turn, since rings look
the same turned by 180 degrees) is applied only when significant at 95%
confidence by Student's t on its residual scatter. With three or four samples
that scatter is itself uncertain, so a fixed number of standard errors would
pass noise. Preprocessing's ring-axis estimate uses the same test.
Equatorial-mount captures therefore keep a fixed field instead of a few tenths
of a degree of spurious rotation.

## Verification

The record below predates the removal of the square and circular matchers;
the tests now exercise alignment points with every motion model.

`tests/test_motion_stacking.py` covers elapsed-time midpoint selection with
irregular timestamps, rejected frames, sparse reference pools, manual anchors,
all four motion models with both AP methods, selection-independent references,
absolute brightness, one-frame output selections, checkpoint continuation and
refusal, old-cache refresh, missing reference support and CPU/CUDA agreement.
The integration regression run passed 406 tests (11 CUDA/hardware skips in the
CPU run); the separate CUDA run passed 46 tests with hardware checks enabled.
A final 56-test run passed after verifying that an invalid manual anchor leaves
the independent preprocessing results available (two CUDA skips).
An independently sampled rotating sphere has lower error against its known
midpoint view than ordinary stacking with either AP method. Older tests whose
truth images are in first/best-frame coordinates explicitly retain that policy.

A bounded real-capture smoke test also processed 16 screened observations
spanning `2024-09-27-1154_3-CK-R-Sat.ser`, using circular APs and Saturn motion.
Both CPU and CUDA retained all 16 frames. Maximum pixel disagreement was
3.654e-11 ADU. This used a fitted silhouette centre, approximate globe/inner-ring/
outer-ring radii of 97/145/221 pixels from prior cache measurements, cached
viewing latitude, the Saturn rotation preset and zero field rotation. A single
raw-frame globe/ring fit was unresolved, so those radii were supplied explicitly.
It is a functional check, not evidence of optimal geometry or better stacking
quality. Inputs, resolved configuration, snapshots and exports are recorded in
`out/motion-stack-integration/`, including `report.json`.

## GPU performance of the globe models

Profiled on a 1-in-20 subsample of 2021-09-13-1123_9-L-Jup (Combined, alignment points,
Fourier weighting, 404 x 404 RGGB), two kernels took 56% of the GPU time:

- **Rank-bin scatter.** With alignment points each frame falls in 16 Fourier rank bins,
  with per-pixel weight maps (Gaussian blend footprints, so about 15.5 bins are nonzero
  at every pixel). Each sample did 16 map loads and 32 float64 atomics per corner on top
  of the main and demosaic sums: 18.2 ms per 8 frames. All of those weights apply at the
  destination pixel, so each frame is now deposited once, unweighted, into staging rows
  (2 atomics per corner), and one atomic-free pass weights it by every bin's map there
  (`triton_warp._stage`, `_bins`). The main, demosaic and layer sums keep direct atomics:
  they stay in L2, where staging them was slower. 18.2 -> 3.75 ms per 8 frames; the sums
  differ only in the order of floating-point additions (3.8e-6 ADU rms on the subsample).
- **Globe map.** Each frame is mapped three times (deposit, drift-tracking prediction,
  alignment-point prediction), in float64, which consumer GPUs run at 1/64 of the float32
  rate. The deposit map now enters the ellipsoid in float64 and does the rest in float32
  (`backends.precision.GLOBE_MAP`); only the small spin displacement passes through
  float32, so placement moves by about 1e-5 px rms (1.6e-4 px at most for a 600 px
  globe) and the stack by 4.5e-6 ADU rms: 2.4 -> 0.6 ms per 8 frames. Prediction maps
  stay float64: errors of 7e-6 px there flipped registration decisions in a synthetic
  surface stack (0.1% of its peak), and they now also return each pose's visible globe
  mask, which drift tracking used to rebuild from about 15 small device operations.

- **Saturn's ring steps.** After the globe map, the Saturn model returns the near ring
  over the globe to field alignment and turns the rings with the planet. In torch these
  were dozens of small device operations per call, each with its own per-pose uploads
  (which wait for the GPU), three times per frame. `triton_warp._saturn_extras` does
  both in one kernel with one table of per-pose values (same arithmetic; 1e-13 ADU on
  the stack).

Same capture subsamples (1 in 20) and settings, warm, before and after (CUDA):

| Model | Frames | Before | After | Stack difference (rms) |
|---|---|---|---|---|
| Combined (Jupiter, alignment points, Fourier weighting) | 3,962 | 37.3 s | 28.0 s | 5.0e-6 ADU |
| Surface (Jupiter) | 3,962 | 37.1 s | 27.7 s | 2.7e-6 ADU |
| Saturn (2021-09-13 Saturn) | 2,714 | 18.9 s | 15.7 s | 3.2e-6 ADU |
| Field (same Saturn capture) | 2,714 | 13.1 s | 11.3 s | 4.8e-14 ADU |

The subsamples carry the fixed set-up (motion template, local quality, calibration);
full captures gain more. The full Jupiter capture (78,992 frames, Combined with
alignment points and Fourier weighting) went from 549 s to 364 s, and differs from the earlier stack by 7.2e-5 ADU rms
(signal mean 103). The rest of the time is shared with ordinary alignment-point stacking
(proxy filters, correlations) and frame reading. Pinned, non-blocking uploads of the many
small host arrays made it slower (pinning costs more than the stall it avoids).
