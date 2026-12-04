# Capture preprocessing

Use the **Preprocess** button or the separate `preprocess` command whenever
fresh measurements are needed. It measures quality, shape and geometry without
reconstructing or replacing the displayed result. The measurements are cached
beside the capture as `<capture filename>.planetrecon-preprocess.npz`. With a
stacking region (x, y, width, height) the frames measured are that window of the
detector, and the cache is `<capture filename>.region-X-Y-WxH.planetrecon-preprocess.npz`:
quality, shape and geometry describe the region (positions in its pixels), and each
region's cache stands beside the whole frame's.

Frame measurements use the configured CPU thread count, limited by the frames
per batch and the number of input frames. There is no separate four-worker or
128 MiB scratch cap. The configured CPU process memory ceiling still applies
to the whole preprocessing job. Source reads remain serial, while independent
frame measurements run concurrently with internal BLAS threading disabled.

With **Device** set to **Auto** or **GPU**, preprocessing uses CUDA after a live
device probe succeeds. Calibration, luminance/binning, Gaussian smoothing and
Laplacian filtering run in float64 batches on the GPU. The CPU still identifies
the largest connected silhouette and measures its shape and supported quality,
using the same rejection rules as CPU preprocessing. This is a hybrid path;
capture hashing, file reads and geometry estimation remain on the CPU.
These filters measure quality only; they do not modify frames used for stacking.

GPU batches are subdivided to fit device headroom and any configured CUDA tensor
budget. One GPU batch is prepared ahead while CPU workers measure the previous
batch; source reads stay on the owner thread and cancellation joins pending work.
If CUDA is unavailable or a batch fails, that batch and remaining work
use the CPU. Progress reports the active backend and fallback reason; cached
metadata records how many frames used CUDA. Results agree to floating-point
precision rather than requiring bitwise equality between devices. Existing
preprocessing caches remain valid and are not regenerated just to change device.
The CLI accepts `preprocess --device auto|cpu|gpu`, defaulting to Auto unless a
configuration file specifies another device.

The [local CUDA replay](../results/real-data/cuda-preprocessing.json) checks the
27,689-frame R Saturn capture against 32 CPU workers. Full preprocessing took
51.0 seconds on CPU and 40.5 seconds with CUDA in one paired run, including
capture hashes and geometry. Screening masks, both selection modes at every
percentage, reference choice and calculated geometry matched; quality scores
differed by at most 3.6e-15. This is local timing evidence, not a universal speed
guarantee. Replay without changing the capture's existing cache using
`python -m tools.benchmark_cuda_preprocessing --path capture.ser --full --out report.json`.

GUI **Stack** always uses those decisions (the former checkbox was removed;
the CLI keeps `--no-frame-preselection`). It validates the cache
and automatically runs preprocessing when it is missing, stale or invalid,
then applies automatic geometry and midpoint prefills before stacking. Motion
runs also refresh inapplicable or incomplete geometry estimates once; required
parameters that remain unresolved still prevent stacking. Successful interface
preprocessing applies all available calculated geometry over manual overrides.
The Geometry tab's **Use calculated values** button restores the same calculations
after subsequent edits; it is disabled while those values are already in use.
Ordinary cache refreshes retain manual edits, and unresolved parameters still
require supplied values. Cancelling during preparation prevents stacking from starting.
Checkpoint resumes retain their existing settings and cache.

Processing with a cached capture normally uses **fast file-metadata validation**, including
across application restarts. After a full check, the cache stores a verification
record bound to its measurement digest, the capture's path, device/inode, size,
modification and change times, input interpretation, and calibration contents.
Matching records avoid rereading the full capture. Changed metadata triggers a
complete pixel check; unchanged pixels refresh the record, while changed pixels
invalidate the cache. Geometry applicability is refreshed on every use.

Opening a capture only displays its cache (`load_cache(..., verify=False)`): the
header, timestamps and calibration are compared, but when the metadata record does
not match the pixels are not reread. The report then carries `verified: False`, and
Stack, preprocessing workflows, batches and SER export validate in full before use.

Validation before use is **optional**. Untick **Validate preprocessing cache** in the
desktop (saved with the other settings), pass `--no-cache-validation` to `stack`, or
`verify_cache=False` to `stack_source`, `export_filtered_ser` or `start_stack_job`. Then
Stack, Batch and SER export trust a cache the way opening does. The header, frame
count, timestamps, interpretation and calibration must still match, and the
measurement digest must hold. However, a changed metadata record no longer triggers
the full pixel read. The result's `preprocessing_cache` provenance records
`verified: False`. Capture-set preprocessing likewise reuses each member capture's
own cache without rereading it (`preprocess --no-cache-validation`). A single capture's
Preprocess always measures every frame. Use this when the captures are known to be
unchanged, for example on read-only drives where no verification record can be saved
and every stack would otherwise reread the capture. Pixels edited in place, with the
header and timestamps left alone, go undetected.

This shortcut applies to concrete SER and AVI adapters. Custom and in-memory
sources still receive full checks. The desktop also passes validation between
its inspection and stacking workers. Library callers can request a strict full
check with `load_cache(..., force_full_validation=True)`. Resumable accumulator
checkpoints retain their separate input validation.

Full cache validation uses the **CPU threads** setting for SHA-256 checksums.
It hashes every observed frame independently, then combines those hashes in
capture order. Results are independent of worker count and batch size. File
reads stay sequential on the owning thread; a bounded queue overlaps them with
checksum work. The queue is constrained by half of total physical RAM and, when
set, half of the remaining process memory allowance. Slow storage can still
limit uncached reads, and reading/decoding limits scaling after hashing is fast.

Existing caches receive one complete check against their original sequential
checksum while the new checksums are computed in the same read pass. Successful
validation adds the file-metadata record and parallel verification data atomically;
subsequent sessions use fast metadata checks without recalculating quality or geometry. Measurements, selection digests
and existing checkpoint identities are preserved. Read-only caches remain usable
but cannot retain this upgrade. Newly preprocessed caches save the verification
record immediately. Preprocess reads a SER or AVI capture once. Screening hashes each
frame as it reads it (`capture_hash.FrameHasher`, on worker threads, giving the same digest as a
separate check). The file record taken before and after proves the capture unchanged in between.
Other sources are also hashed before measuring. Geometry estimation rereads only a sample of
frames. Cancellation leaves an existing cache intact and joins its workers.

The [Saturn validation replay](../results/real-data/parallel-cache-validation.json)
checked all 27,689 frames. The old checksum scan took 7.3–7.8 seconds with the
capture already in the filesystem cache and zero physical disk reads. On a
temporary copy of its existing preprocessing cache, subsequent loads without a
session receipt took 9–13 milliseconds using the new metadata record. The
original cache and its measurement/selection identity were preserved by this test.

New GUI and CLI runs default to local patch alignment and the upper 50% quality
range. CLI callers still run `preprocess` explicitly before stacking. With local alignment disabled and
100% selected, runs without a cache apply only their existing validity, saturation
and registration checks. A stale or corrupt selected cache
requires another CLI Preprocess action or disabling cache use. Input files are not
modified.

The GUI shows quality exclusions, shape exclusions, overlap, other invalid or
saturated frames, the unique total excluded, and the retained frame count before
a run. Missing targets and clipped silhouettes count as shape failures. Toggling
cache use updates the display; changing input/calibration settings marks the
counts unverified until inspection or preprocessing validates them.

```sh
.venv/bin/python -m planetrecon preprocess --path capture.ser
.venv/bin/python -m planetrecon stack --path capture.ser --device gpu
.venv/bin/python -m planetrecon stack --path capture.ser --device gpu --stack-percent 25
.venv/bin/python -m planetrecon stack --path capture.ser --no-frame-preselection
```

`preprocess --config settings.json` accepts calibration and geometry settings;
`--bayer` and `--cadence` provide direct overrides. To choose another cache
location, use `preprocess --cache measurements.npz` and
`stack --preprocessing-cache measurements.npz`.

Python callers can call `preprocess_source(source, config)` independently, then
`stack_source(source, config, preprocessing=selection)` with its returned
selection. File-backed sources also save/load the sidecar automatically. Set
`ReconstructionConfig(frame_preselection=False)` to ignore preprocessing.

## Recorded exposure

Blank **Exposure (s; blank = recorded)** automatically uses recorded integration
time. The SER reader recognizes the capture-settings telescope field
`fps=...gain=...exp=...`, where `exp` is milliseconds, and preserves the original
header text. Jupiter records 20 ms, both Mars captures 3 ms, and the local Saturn
captures 13–33 ms. Input inspection shows the recorded value; the blank field's
placeholder follows the current capture. Enter seconds to override it, or 0 to
disable the midpoint offset. CLI `stack --exposure` is the equivalent override.

Geometry preprocessing, exposure-midpoint poses and motion-during-exposure checks
use that effective value. Result metadata records its value and origin separately
from the requested configuration. Changing recorded exposure invalidates cached
geometry suggestions while preserving reusable quality/shape measurements.

This is a writer convention in a text field, not a dedicated field in the
[SER format](https://siril.readthedocs.io/en/latest/file-formats/SER.html).
Unknown/malformed fields are not interpreted as exposure, and timestamp cadence
is never substituted for integration time. Files without recorded exposure use
zero midpoint offset unless the user supplies a value. Existing saved numeric
exposure settings remain explicit overrides.

## Optional frame selection

New GUI and CLI runs default to **Quality range, 50%**, with local patch alignment.
This combination gave the best result in user testing. Choose **100%** to use all
screened frames, and disable local alignment to use global registration.

After Preprocess, choose **Quality range** and **Upper quality range (%)** in
Capture. At 50%, retain scores strictly above `(best + worst) / 2`.
For percentage `p`, the cutoff is `worst + (best - worst) * (1 - p / 100)`.
The extrema are the scores of accepted frames and of frames rejected only for
low quality. Frames rejected for shape, no target, clipping, saturation or
invalid data are left out, because their scores are not measurements of the
target: a noise speck taken for the planet can outscore every real frame and
push the cutoff above them all. Screening still applies to the selected frames,
and such frames can lie outside 0–100% on the graph. This is not a
percentile or fixed frame count. Equal-to-cutoff scores are excluded; a flat
quality range and 100% retain all screened frames. CLI: `stack --stack-percent 50`;
Python: `ReconstructionConfig(stack_percent=50, frame_selection_mode='quality_range')`.

**Frame count** retains a ranked percentage of screened frames, highest quality
first. Ties choose the earlier frame and counts round up.
CLI: `stack --selection-mode frame_count --stack-percent 50`.
Saved configurations containing a percentage but no selection mode preserve their
earlier frame-count meaning. The GUI reports actual planned counts before
registration rejection; different quality estimators can give different counts
at the same range cutoff.

Lower values trade noise for less seeing blur, with no sharpening. A value below
100 requires a matching cache; changing mode or percentage reuses measurements
without overwriting the cache. Disabling cached preprocessing disables this
selection too. It applies to CPU/GPU, Bayer/RGB/mono and motion-compensated
stacking. An explicit reference must remain in the subset; automatic reference
uses its highest-quality frame. Resume requires the same mode, percentage and
selected frames.

## Optional local seeing alignment

The **Motion model** setting is not a planet selector. **None** performs ordinary
colour or mono stacking of any planet, including Saturn and its rings. The
optional local alignment below also works on Saturn with that setting.

**Saturn** selects a separate globe/ring motion-compensation model. It currently
requires manual **Signed observer latitude** and **Globe equatorial radius**
in Geometry, plus **Inner ring radius** and **Outer ring radius** in Saturn.
GUI angles are in degrees and radii in detector pixels. Ring detection is
diagnostic; an ellipse alone does not determine the signed viewing orientation,
and preprocessing does not supply a complete physical Saturn setup. Stack
lists all missing values together and opens the first required field. Inspect
and Preprocess remain available before those values are supplied. Do not enter
zero simply to bypass the check: zero means an edge-on ring plane.
Saturn preprocessing therefore does not apply the equator-on latitude assumption
used for unresolved viewing geometry in the globe model. Cached suggestions
based on that assumption are also excluded. Switching to Saturn clears an
automatically assumed latitude and its dependent motion prefills, while preserving
values you entered yourself, including an explicit zero.

GUI **Stack** always uses local alignment (CLI `stack --local-alignment`). It applies only with cached preprocessing
and Motion model **none**. It keeps the same selected frames and uses the
highest-quality selected frame as the coordinate anchor. Up to 64 of the
best selected frames form a cleaner alignment template; input colour samples
are resampled only once at the combined global and local displacement.

For Bayer captures, the experimental local path uses all colours for registration:
0.25 R + 0.5 G + 0.25 B from bilinear RGB interpolation. Cached screening weights
and original raw colour samples are unchanged. Global alignment still uses its
existing green proxy. This improves both Jupiter comparison metrics slightly,
with additional processing cost; weak red/blue controls show no consistent gain.
Existing green-template Bayer local checkpoints require a fresh run because the
registration algorithm version has changed. Monochrome processing is unchanged.

The matcher compares normalized, band-limited texture in overlapping 65-pixel
patches spaced 32 pixels apart, within a ±3-pixel search. Weak, poorly correlated,
ambiguous and search-boundary matches fall back towards global alignment.
One-dimensional stripe texture cannot constrain both displacement axes and is
excluded. A deformation that collapses or folds image coordinates falls back
to global alignment for that frame. These filters affect registration proxies only; no sharpening is
applied to output images. Frames smaller than 71 pixels on either side, or with
fewer than four screened frames, retain global alignment with a warning.

CPU and CUDA use equivalent float64 calculations. The CUDA implementation batches
patch comparisons and supports dense mono/RGB/CFA backprojection; runtime CUDA
failures retain prior sums and continue on CPU. Resume preserves the stored
template and requires matching selection, calibration, settings and input.
Cancellation during template construction produces no partial accumulator state.

This remains optional: the full Jupiter comparison shows a modest improvement
with additional processing cost. The all-colour registration adds a further
0.086% matched-RMS improvement over the original local option on this capture.
A conventional stack is a comparison image, not ground truth, and this does not
establish a universal benefit or complete scientific qualification.

Stacking uses the original cached quality scores as linear frame weights.
The stronger squared-weight experiment was removed after visual review.
Existing standard-weight jobs and checkpoints remain usable; jobs that enabled
squared weighting require a fresh stack with standard weights.

## Cache validity

Input inspection and preprocessing report capture duration from the first and
last per-frame timestamp. For SER, integer 100 ns trailer ticks are subtracted
before conversion to seconds, preserving small intervals at large absolute
epochs. Irregular cadence and dropped-frame gaps remain part of the duration;
the last exposure's unknown length is not added. Measured timestamps take
precedence over a supplied cadence. Missing timestamps require an explicit
cadence to estimate seconds. Equal timestamps are retained at their recorded
time, without deleting images or interpolating a guessed cadence. Duration
remains the recorded first-to-last span; timing reports count duplicate
intervals. Rotation-rate fitting excludes zero-length intervals. Reversed times
or a multi-frame recording with no positive time span remain invalid.
A single timestamp has zero span.
The GUI capture line, SER metadata and preprocessing report expose this timing.

Cache identity hashes **all observed pixels**, frame layout/colour, bit depth,
timestamps and actual calibration tables/settings. It distinguishes indexed
subsets of the same source. Thread count, device, batch size and reconstruction
geometry can change without invalidating quality/shape decisions. Full validation
reads the observations but does not repeat quality or shape estimation; unchanged
desktop inputs reuse the session check described above.
Geometry suggestions with incompatible new timing/viewing settings are labelled
outdated independently of the still-valid frame selection.

Writes are atomic. Cancellation and failed analysis retain the previous cache.
The input is checked before and after analysis to catch changes during the pass.
Accumulator resume verifies the cached accepted indices and weights as well as
the original input/configuration; refreshing only geometry suggestions does not
invalidate otherwise identical sums.

## Quality estimator and attribution

Emil Kraaikamp describes AutoStakkert's [noise-robust gradient estimator](https://astrokraai.nl/autostakkert.php)
and subsequent [Laplacian estimator](https://www.astrokraai.nl/software/secret_2018_JLD.php).
PlanetRecon implements an explicitly specified adaptation of that estimator
family, not a verified reproduction of AutoStakkert's proprietary formula or
its Noise Robust control. Its public description does not establish the exact
kernel, normalization and noise-filter parameters used here.

For each calibrated, finite, unsaturated frame:

1. Form a luminance measurement plane using 2×2 area means. Each Bayer cell
   averages its R, G, G and B samples, suppressing the colour lattice without
   demosaicing the data used for reconstruction. RGB uses weights ¼, ½, ¼ and
   then the same area bin; mono uses the area bin directly. Odd trailing rows
   and columns are omitted from measurements only. Mono/RGB below 10 pixels
   on either side use their original grid.
2. Apply a Gaussian with σ = 1 measurement pixel to suppress detector noise.
3. Estimate sky from the median border intensity and sky noise from 1.4826
   times its median absolute deviation. The silhouette threshold is the
   larger of 15% of peak contrast and six times sky noise above sky.
4. Keep the largest connected silhouette (at least nine measurement pixels),
   excluding detached moons and isolated hot pixels. Reject absent targets
   and silhouettes touching a measurement-grid edge.
5. The score is the mean squared four-neighbour discrete Laplacian of the
   smoothed plane over the silhouette dilated by two measurement pixels,
   excluding the outermost image border. Larger scores mean sharper frames.
   There is no brightness normalization by default, so a frame dimmed by
   cloud or haze scores lower, as its signal-to-noise ratio is lower. This
   filter is only for measurement, not sharpening.
6. Record the mean smoothed brightness over the same region, the sky level,
   and a pixel noise line, variance = slope × brightness + offset. The line
   joins mean squared responses of Immerkær's noise operator (an outer
   product of [1, −2, 1]; white noise of variance s² gives 36 s²) inside the
   disc three pixels clear of the limb and on the sky six pixels clear of the
   silhouette. Mean squares count 8-bit quantisation as the noise it is.
   These feed only the optional transparency compensation below.

## Optional transparency compensation

**Compensate variable transparency** (`--transparency-compensation`,
`ReconstructionConfig(transparency_compensation=True)`; default off) is for
captures through passing cloud or haze. Quality becomes

    max(score − G · (slope · brightness + offset), 10⁻⁶ · score) / max(c / c̃, ½)²

where G is the quality filter's squared-Laplacian energy per unit white-noise
variance (≈ 0.112), slope and offset are the medians of the frames' noise
lines, c is the frame's brightness above the sky and c̃ its capture median.
A sharp frame through thin cloud then keeps its rank. Brightness normalisation
alone is not enough: photon noise is typically a third to two thirds of the
score in real captures, and dividing it by the squared brightness rates dim
frames as sharper than they are. Compensation restores frames only down to
half the median brightness; below that, noise dominates the score and a small
noise-model error would rank a frame through thick cloud as sharp.

Screening (the low-quality and size cuts), best-frame selection, the quality
weights, the automatic reference frame and the graph all use the compensated
scores, recomputed from the cached measurements; the cache and its digest are
unchanged. Frames are still summed as recorded: for photon-limited data equal
raw weights already make the best use of a dim frame's photons, and scaling it
up would amplify its noise. Motion stacking, with or without the option,
divides each frame by its transparency and weights it by the same factor, which
keeps those sums and stops time-varying weight maps from following the haze
(docs/motion-stacking.md). Alignment-point ranking is unaffected: local
quality has always been normalised by local brightness. Caches made before
these measurements still load with compensation off; with it on, **Stack**
preprocesses again and **Preprocess** refreshes them.

Checked on 300 frames each of real captures (Saturn R and L, Mars L3, Jupiter
colour), with half the frames dimmed to 40–100% by scaling and adding the
matching photon noise: compensated scores reproduced the undimmed ranking with
Spearman 0.966–0.986, against 0.38–0.52 uncompensated. Dimmed frames scored 3–7%
below their undimmed selves, and 8–14% below below 55% brightness, where the
half-brightness limit applies; brightness normalisation without the noise term
rated them 3–82% above. On the undimmed captures compensation left the ranking
at Spearman 0.988–0.999 against the default scores. The Jupiter capture's noise
is correlated between neighbouring pixels (lag-1 0.59), which the noise operator
underestimates; the median noise line still held its ranking at 0.973.

## Planet dimensions and rejection

The silhouette's binary second moments determine its principal axes. Project
its pixels along both axes, including the projected extent of each pixel, to
obtain apparent width and height in original detector pixels. The major axis
is treated as horizontal separately for each frame, so camera roll does not
turn a broad ring system into an apparent height increase. Width and height
have separate statistics; neither is forced to equal a circular diameter.

These are *apparent illuminated silhouette* dimensions including attached
rings and phase, not a recovered globe diameter or a uniquely determined
physical equator. A crescent's longest apparent axis can be its polar direction;
a near-circular disc does not constrain orientation. Ring/phase modelling in
the reconstruction remains controlled by the existing geometry settings.

Over frames with valid quality and complete silhouettes, calculate arithmetic
means and population standard deviations (`ddof=0`). Make one simultaneous,
non-iterative selection:

- Reject quality **below mean − 2σ**. High-quality frames are retained.
- Reject either apparent dimension **outside mean ± 2σ**, with the mean and σ of
  the frames within 6 robust σ (1.4826 × the median absolute deviation) of the
  median (all frames when over half measure identically).
- Keep equality at the boundary and constant/single-frame populations.

The size gate keeps a run of gross outliers from widening the bounds until they
pass. In 2026-11-24-1050_3 an obstruction sweeps across Saturn over the last
~9000 frames. Their shrinking silhouettes raised the width σ from 2.2 px to 53 px,
so 267 frames with a cut ring ansa (312–413 px wide against 424 px) were accepted.
With the gate all of them are rejected, along with about 5250 marginal-size frames
the inflated bound had admitted. The other four captures of that night change by
0–6 frames. A cache screened with the earlier ungated bounds is screened again
from its stored measurements when it is next loaded, with no frame reread, and
saved with a new digest. Capture-set caches built on it then become stale and
are merged again.

With the **Moon (surface fills frame)** preset (docs/rotation-presets.md) there is no
silhouette: quality covers the whole frame, width and height are the frame's own and no
frame is a clipped target.

The finite/saturation, missing-target and clipped-target rejections happen
before statistics. All three statistical tests use the same initial valid
population. With few frames or many bad frames, two-sigma filtering has limited
discriminating power; it does not guarantee a particular retained percentage.

## Reconstruction, progress and continuation

The next pass processes accepted frames in their original order, retaining
original indices, timestamps and calibration. Translation and ordinary
geometry stacking reuse the measured quality as their accumulation weight.
Saturn retains its existing region-masked globe-texture weighting to avoid
mixing illumination boundaries. Raw CFA backprojection and final RGB completion
remain the image formation steps; no sharpening is added.

Automatic reference selection uses the **highest-quality retained frame** from
the preprocessing cache, in both ordinary and geometry processing. Ties choose
the earliest original frame index. The GUI and CLI cache report show this index;
existing caches already contain the required scores and need no new pass.
The reference is loaded before processing the first batch, even if it occurs
later in the capture, and remains the same across checkpoint continuation.
With no cache or cache use disabled, automatic selection uses the first usable
frame. The Capture reference value `0` selects this automatic behaviour. An explicitly
selected nonzero reference that fails screening produces a clear error. Geometry
estimation samples accepted frames across the capture and retains original times.

The [Jupiter reference check](../results/preprocessing/best-reference-validation.json)
selects original frame **1947** (counting from zero). CUDA stacking and CPU surface
processing use it before their first batch. Re-estimating geometry with this
reference still leaves Jupiter's rotation unresolved; reference selection alone
does not supply a reliable spin rate.

Preprocessing uses bounded source batches and retains four scalar measurements
per frame, using CPU or hybrid CUDA/CPU execution as described above. The
GUI shows preprocessing progress without replacing an existing image with an
empty preview. Cancellation raises `InterruptedError` in the Python API and
does not replace a cache or accumulator checkpoint. Resuming reuses validated
cached decisions before continuing the saved sums. Operator versions reject
incompatible older checkpoints.

Result metadata includes `preprocessing`: estimator parameters, mean/standard
deviation/cutoffs, accepted counts and original zero-based rejected indices
grouped by reason. A frame can fail more than one test; reason counts must not
be summed to obtain the unique rejection count. Existing reconstruction rejection
checks (such as maximum registration displacement) can reject additional frames.

The locked R9 scientific ranking in `planetrecon/rank.py` is unchanged.
Unit fixtures that exercise flat fields, raw lattice algebra or cropped textures
explicitly disable whole-planet screening; the dedicated preprocessing tests
exercise independent preprocessing followed by optional cached reconstruction.

## Development validation

The [standalone cache validation](../results/preprocessing/cache-validation.json)
reused the saved Jupiter measurements on the RTX 5070: 3,341 frames retained,
408 excluded (81 quality, 348 shape, 21 overlapping), with identical RGB pixels
and validity to the previous screened reconstruction. The cache implementation
passes the full suite (434 passed, 41 opt-in skips), including separate GUI/CLI
actions, optional reuse, pixel/calibration invalidation, corruption and cancellation.

[Recorded validation](../results/preprocessing/capture-validation.json) includes
410 passing tests and 41 opt-in skips, exact screened checkpoint continuation,
and a 32-frame CPU/CUDA comparison with identical selection and validity
(maximum RGB difference 5.13×10⁻¹¹ ADU).

The full 3,749-frame Jupiter capture retained 3,341 frames on the RTX 5070.
There were 81 low-quality, 178 width and 190 height failures, with overlap;
408 unique frames were rejected. Apparent dimensions averaged 378.69×352.53 px.
Preprocessing plus reconstruction took about 109 seconds. Against the supplied
unsharpened conventional stack, the existing position/gain/offset comparison
gave relative RMSE 0.005319 (previously 0.005627). This is a development
comparison of both filtering and weighting changes, not independent qualification.
Uniform 128-frame samples of each remaining capture also produced usable
silhouettes; neither Mars recording was interpreted as mono. Those sampled
checks do not substitute for full-capture runs.

## Geometry suggestions

Preprocessing also prefills **Globe flattening** from the median retained
silhouette minor/major ratio `q`. For a supplied observer latitude `B`, it uses
`f = 1 - sqrt((q² - sin²(B))/cos²(B))`; this is the oblate projection relation
in [Braga-Ribas et al. (2013), equation 2](https://audreythirouin.wordpress.com/wp-content/uploads/2013/12/bragaribas2013.pdf),
with latitude complementary to their polar aspect angle. Unknown latitude uses
an explicitly labelled equator-on approximation, `f = 1 - q`.

At least 12 retained silhouettes are required. Ring/Saturn models, ratios below
0.75, robust ratio scatter above 0.03, incompatible latitudes and near-pole-on
views remain unresolved. The reported scatter describes frame variation, not a
complete physical uncertainty. Mild phase, limb darkening and seeing can still
bias the illuminated outline. User-entered flattening is preserved, and stale
automatic values clear when a later preprocessing pass cannot estimate it.

Accepted frames also supply three averages aligned to the highest-quality
retained frame (up to 32 frames each, plus the reference if outside those groups,
reduced to at most 256 pixels per side) for a small-angle projected-sphere
motion fit. The globe centre and equatorial radius come from each average's
limb: the steepest outward edge along 180 rays, then a robust ellipse fit
(`fit_limb_ellipse`). Rays end at the frame edge, and weak or outlying edges are
dropped. Brightness-weighted moments are used only when the limb is too small or
too poorly constrained (Saturn keeps its own globe and ring fits). The centroid
is pulled towards the brighter side by belts, limb darkening and phase. On the
2021-09-13 Jupiter capture (phase about 5°, terminator near one equatorial end)
it sat 4.3 px from the limb's centre. Surface derotation then moved limb light on
one side as globe and left the other side's globe light still, which doubled the
limb at both equatorial ends. The silhouette's thresholded width also overstated
the radius by 2.5 px. Seeing blur moves a limb-darkened limb's steepest edge
inwards evenly (about 1 px), and phase moves the terminator side's edge inwards
by R(1 - cos phase) (0.7 px on that Jupiter capture).

Each later average is first centred on its fitted limb, which spin does not move; depth-dependent surface drift and image roll are then fit jointly
with SciPy's robust least-squares solver. No free translation is fitted: inside
the texture mask (radius 0.85) projected drift is nearly a uniform shift, so a
translation trades against it. On a 2021 Jupiter capture that made the two
intervals disagree (2.1x the true spin, unresolved). With the limb fixing the
centre, they agree within 7% and match the Jupiter preset within 5%.
Consistent, significant motion in both time intervals can supply signed surface
and field rates and a pole orientation. Timestamps or a supplied cadence are
required for rates per second. Unknown observer latitude uses an explicitly
labelled equator-on approximation. The pole direction is an image-coordinate
convention, not physical north.

The measured drift fixes the spin axis and the direction its texture moves.
When the spin sense is known (a planet preset, reversed or not, or an explicit
nonzero rate), it picks the pole end that makes that drift; the GUI then keeps
the preset or explicit rate. Otherwise the configured pole keeps its branch and
the surface-rate suggestion carries the sign. Changing only the spin sense later
(reversing the preset or the rate's sign) flips the cached pole by 180° and the
rate's sign without preprocessing again. Caches from an older estimator version
ask for Preprocess to run again. Saturn estimates from the ring and globe limb
fit do not use surface motion, so they stay valid when only that estimator
changes, except those whose field rate was never tested for significance.

A stable mildly oval silhouette supplies an initial pole-axis hypothesis when
surface motion is unresolved; this assumes its major axis is equatorial and
can be biased by phase. Ring/strong-phase captures require a supplied globe
radius for the spherical motion fit. Unconstrained rotation is left unset.

The GUI prefills Geometry for the next run and preserves user edits, including
explicit zeros. New captures clear unchanged automatic values; unresolved new
estimates clear stale automatic rates. Runs with an accumulator checkpoint
retain their settings to preserve resume compatibility. Estimates remain in
result metadata. The active reconstruction configuration is never changed.

A blank surface rate **blocks Surface, Combined and Saturn runs**: an unresolved
estimate is not a measured zero or an inferred planetary rotation period. Run
Preprocess to obtain a supported estimate or supply a known rate. Entering zero
explicitly disables that component. Motion model None performs ordinary stacking.
If an automatic field-rate estimate is unresolved, the motion run also stops;
enter a known field rate or explicitly select zero. Inspection and preprocessing
remain available with incomplete geometry. Edge-on Saturn rings are unsupported
by the reconstruction model and now block a Saturn run instead of disappearing
behind a masked-output warning.

When the field rate is blank, Field, Combined and Saturn modes alternate rotation
and translation estimates on their sampled estimation images for four bounded
refinements. Otherwise camera drift can be mistaken for rotation, or translation
can absorb genuine rotation. Saturn uses exposed rings to constrain translation,
keeping a spinning bright globe feature out of that estimate; an unresolved ring
match cannot supply a measured translation or a field-rate sample. Samples whose translations exceed
`max_shift_px` do not contribute to the rate fit. Remaining valid samples are
paired using their actual measured elapsed times, so an unusable middle sample
does not disconnect valid endpoints. Rejected angles are excluded before angle
unwrapping and equal timestamps still cannot supply a rate. The fitted sample translations are recorded in
geometry diagnostics. This alignment resamples estimation images only.
Polar rotation fitting correlates corresponding radial rings before combining
their evidence. Opposite angular patterns at different radii therefore cannot
cancel through a radial average. Each ring's mean brightness is removed, so a
radial brightness profile alone does not supply rotation information. Angular
sampling scales with the observed radius to resolve detector-scale detail.
If the initial polar fit is unresolved, a second pass samples radii no more than
one detector pixel apart with cubic interpolation of the estimation planes.
This can recover narrow visible features missed by the initial 24 radii. The
retry preserves the same limb exclusion and correlation/texture thresholds;
radial brightness alone and uncorrelated noise still cannot supply rotation.
Already-resolved fits keep their initial estimate. A blanket change regressed
Bayer drift controls, so dense sampling is limited to this unresolved-fit retry.
The sampling policy is recorded in geometry checkpoint identity.
The periodic correlation is interpolated before choosing its strongest peak,
reducing the risk of a weaker repeated feature winning by landing on a coarse grid bin.
This interpolates estimation evidence only; raw image samples are unchanged. This does
not resolve ambiguity between globe spin and field rotation or supply missing
physical geometry.
Only complete circles inside the observed detector are used for polar fitting.
Off-detector padding cannot provide angular texture or authorize a motion run;
an insufficient observed interior leaves the angle unresolved. For cropped discs
in Field mode, camera drift is also fitted on shared observed interior pixels,
excluding the rotated detector boundary, the sampled limb and their complete
smoothing footprints. Frames with unresolved matching are rejected. Explicit zero field
rates retain ordinary static translation tracking.
For automatic cropped-field rates, polar samples come directly from each frame
about its fitted centre, using only circles observed in both frames. This avoids
a second interpolation and filled borders from recentering. Rotation and drift
are refined together until successive offsets and the rotation displacement at
the configured radius change by less than 0.001 pixels, with a 64-round limit.
Samples that do not settle cannot supply an automatic rate. This is a numerical
stability check, not a guarantee of physically correct geometry. The estimator
method binds checkpoint identity so older accumulated sums cannot be resumed
under the changed fit.
Shared-surface, exposed-ring and cropped-field matchers refine translation with
a joint two-dimensional quadratic peak fit. Tilted features couple the horizontal
and vertical offsets, so fitting those axes separately can bias both coordinates.
The fitted peak must be a supported local maximum inside the observed three-by-three
neighbourhood; flat, ambiguous or unsupported matches still stop the run. Exact
integer matches remain exact. The changed peak method is recorded in geometry
checkpoint identity, preventing continuation of sums made with the previous fit.

Field, surface and combined modes retain subpixel translation tracking. They predict
the registration reference at each frame's time with the selected motion model
before estimating the remaining translation, then backproject raw observations
once with the combined transform. Surface and combined modes with nonzero globe
spin match only shared visible interior texture. Newly exposed longitudes and
the interpolated limb, including their full smoothing footprints, cannot set a
camera displacement. The reference globe also needs a complete observed pixel
neighbourhood before its support is warped: foreshortening can otherwise stretch
an interpolated reference limb into apparently useful interior texture.
For Bayer captures, unresolved geometry estimation retries with RGB luminance.
Each unresolved green tracking match retries observed colour detail against the
same reference frame, both during preflight and in later processing. A failed
sample match therefore does not change the tracking proxy for other frames.
This lets red or
blue structure constrain motion when green is flat. Both attempts use the same
support, peak and ambiguity checks; failure in every colour still stops the run.
The colour proxy is bilinear RGB luminance for estimation only; original CFA
pixels enter accumulation directly and existing green/cached quality weights
are retained. Reference-support and colour-retry policies bind checkpoint identity.
Frames whose drift cannot be resolved (corrupt or cut frames, including a geometry
estimation sample such as a capture's last accepted frame) are rejected and reported
as `unresolved_tracking` with their indices, however many there are (see
docs/capture-sets.md). Only when no estimation sample besides the reference frame can
be tracked does the run stop, since the geometry itself is then in doubt. This requires resolvable shared texture and correct supplied
geometry; it does not determine an unknown rotation rate. Zero-spin tracking
keeps its existing whole-image matcher. The configured centre anchors the reference
frame; `max_shift_px` rejects excessive tracking displacement. Saturn without
moon tracks also follows camera drift using resolved exposed rings. Static
geometry uses the whole reference; globe-spin correction instead matches the
rings, excluding the globe and its smoothing footprint. With field rotation,
the ring reference is first rotated to the frame's orientation. A proposed drift
must improve correlation beyond the interpolation mismatch measured by rotating
the reference forward and back. This conservatively leaves smaller, unresolved
corrections at zero. Missing rotated-capture pixels and their full smoothing
footprints are excluded from matching.
Weak or ambiguous ring matches also stop the run. Already-read estimation frames
are checked before publishing reconstruction previews or saving sums; a failure
in another frame stops processing when that frame is read. A failed run is never
returned as a completed stack. Check the geometry and reference frame or select
Motion model None; the application does not silently fall back to fixed centres.
This requires the supplied globe/ring dimensions and does not detect physical
ring geometry. Explicit detector moon tracks still require fixed centres.

Zero surface rotation bypasses the spherical round trip; bilinear coordinates
within 10⁻¹⁰ pixels of integer sites are snapped consistently in sampling and its
adjoint to prevent round-off from creating spurious CFA support. Coverage and
validity display levels start at zero so uniform positive support stays visible.

The [Jupiter surface regression](../results/preprocessing/surface-tracking-validation.json)
uses 96 frames distributed through the capture, with 89 retained by its own
preprocessing pass. In that historical validation, with the surface rate blank, the corrected surface result
matches the no-motion-model aligned stack within 3×10⁻¹³ ADU, with identical
validity. Relative RMSE against the supplied conventional unsharpened stack
improved from 0.017708 to 0.007212. This bounded development comparison does not
establish Jupiter's rotation rate or replace full-capture qualification. Current
runs require an explicit zero to request that tracking-only surface configuration.

The synthetic validation covers both spin signs, tilted poles, tracking-only
motion, both image-roll directions and signed viewing latitudes. The local
[Jupiter diagnostic](../results/geometry-discovery/jupiter-estimate.json) gives
an initial silhouette pole angle of 1.91°, but surface motion is unresolved
and no rotation rate is prefilled for that capture.

## Frame quality display

The desktop **Frame quality** tab shows the validated per-frame preprocessing
measurements. Opening a capture always loads its first captured frame as the input
preview (never a previous capture's image or result); with a cache it also loads the
graph. Startup restores preferences without reopening
the previous capture; a capture explicitly passed as a launch argument is opened.
Validation reports frame progress and can be cancelled. A missing or incompatible cache
can be refreshed with **Preprocess**, which also loads the preview and graph
when it finishes. There is no separate inspection button. These actions do not
start stacking; **Stack** starts the stack.

Switch between capture order and descending quality rank. The vertical axis
maps the capture's worst and best finite measured qualities to 0 and 100;
identical scores are displayed at 100. Green marks selected frames, orange marks
screened frames below the current selection, and red marks preprocessing
exclusions. The mask strip also marks excluded frames with no quality score.
Hover for the original frame number (starting at 1), score and screening reasons.
Large captures retain each display column's quality extrema and exclusion marks.
**Disc brightness** overlays each frame's brightness above the sky relative to
the capture median, on its own scale from zero, so passing cloud shows as dips;
it needs a cache made with the brightness measurements. Toggling **Compensate
variable transparency** reloads the graph with the scores the stack will use.

The first capture frame appears below the graph. **Frame** (a number box and a slider
in capture order) shows any frame of the capture, preprocessed or not; the slider
loads its frame on release. Click the graph or its mask strip to display that
observation, including screened-out frames. In quality-rank
view, clicks map back to the original capture frame number. A white marker shows
the displayed frame. Drag the divider to resize the graph and image. Display
levels stay fixed to the first frame so brightness changes remain visible.
Frame browsing reads only the requested observation, in the window's own process
with the capture interpretation of the loaded preview, so it is immediate.

The dashed marker follows **Upper quality range (%)** immediately. Selection
uses the stacker's exact strict cutoff and screening mask; 100% and a flat range
retain all screened frames. **Frame count** mode uses the existing stable ranking
and displays the corresponding mask without implying a quality threshold for
tied scores. Disabling cached preprocessing makes the graph neutral and removes
the cutoff. Masks describe selection before registration and other run-time
rejections. Changes to input/calibration settings clear unvalidated measurements.

Plot arrays travel only in inspection/preprocessing worker events, not in result
provenance or exported metadata. Existing cache files need no conversion.

## Filtered SER export

After opening or preprocessing a SER capture, use **Export SER…** on the
**Frame quality** tab to save the green selected frames. The export applies the
cached quality and size exclusions plus the current **Upper quality range (%)**
or **Frame count** selection. Cached preprocessing must be enabled and validated;
no stack needs to be run first.

Enable **Export quality >** to enter an absolute Kraaikamp-style estimator score,
as shown by the graph's **Absolute quality** mode or frame score readout. This
exports only frames with scores strictly greater than the entered value;
scientific notation is accepted. It overrides the stacking percentage/count
selection while retaining cached size and other preprocessing exclusions.
The export row shows the resulting frame count; the graph colours still show
the stacking selection. The setting is remembered across restarts. Leave it off
to export the green selected frames as before. This uses PlanetRecon's existing
estimator adaptation described above, not a calibrated AutoStakkert score.

Frames stay in their original capture order even when the graph is sorted by
quality. Full detector frames are copied byte for byte, preserving bit depth,
mono/Bayer/RGB data and each retained frame's timestamp when present. Calibration,
alignment, debayering and brightness normalisation are not applied. Explicit
Bayer/endian overrides are recorded in the output header so other readers use
the chosen interpretation. The original capture is never replaced.

The standalone SER tool (`planetrecon ser`) uses the same export. Its **Frame
selection** offers the quality range, frame count and absolute quality as one
choice, and its graph colours and cutoff line always show the frames that will
be exported. Its preprocessing measures quality and shape only and records that
geometry was not estimated. **Batch export…** applies the current selection to
several captures in turn, preprocessing any capture without a matching cache
first, and writes `<capture stem>_filtered.ser` for each into one folder. It
refuses to start if two captures would share an output name or an output would
replace a selected capture.

The save dialog suggests `<capture stem>_filtered.ser`. Export runs in the
background with frame progress and a **Cancel export** button. The destination
appears only after a complete export; cancellation or failure leaves an existing
destination intact.
