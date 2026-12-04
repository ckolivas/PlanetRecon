# PlanetRecon

by Con Kolivas

Planetary capture stacking for monochrome, RGB and raw Bayer SER and AVI captures,
with motion models for rotating planets (field rotation, globe surface rotation,
and Saturn's globe and rings), on CPU or CUDA.

The [status matrix](docs/status.md) lists implemented features and remaining
qualification work. Development proceeds as needs arise, without a fixed plan.

## Application overview

The W04–W08 prototype opens a SER or AVI capture,
runs an owned cancellable baseline stack (mono / RGB / raw CFA RGB),
and shows it in a Qt6 raster shell. W09 adds field rotation and a rigid
oblate-globe surface model as composable operators, with geometry-aware
accumulation, coverage masks and degeneracy warnings. W10 adds Saturn as
separate globe and ring layers with near/far occlusion, illumination masks
and moving-moon masking. GPU `auto`/`gpu` probe live CUDA operators
and fall back to CPU when the PyTorch build cannot run the device (Debian
torch 2.6 does not support RTX 5070 / sm_120). Default CPU thread cap is 32.

The separate **Preprocess** action [caches quality, shape and geometry measurements](docs/preprocessing.md):
a noise-robust Laplacian quality estimate rejects frames below mean − 2σ,
and apparent width/height reject frames outside mean ± 2σ (of the frames within
6 robust σ of the median, so a run of occulted frames cannot widen the bounds)
before stacking.
The detected silhouette axes account for tilt, phase and attached rings.
Recorded SER exposure is read automatically from supported capture-settings
headers for geometry midpoint calculations. Leave Exposure blank for automatic
metadata use; manual seconds override it. Frame cadence remains separate.
The GUI always stacks with the cached screening decisions (there is no checkbox)
and shows exclusion counts before processing. GUI **Stack** validates the cache and performs
preprocessing when needed; startup and capture selection do not start analysis.
Use `planetrecon preprocess --path capture.ser` from the CLI;
`stack --no-frame-preselection` uses global alignment and ignores cached decisions. After preprocessing,
the stack percentage defaults to 100% for new GUI and CLI runs: every
screened frame can contribute, and Fourier weighting (below) decides how much
at each scale. A lower **Quality range** percentage caps the frames; 50% keeps
scores strictly above `(capture best + capture worst) / 2`, then applies screening.
**Frame count** (`--selection-mode frame_count`) instead selects a ranked
percentage of screened frames. The GUI shows the actual retained count.
Neither repeats preprocessing nor adds sharpening. These optional controls help
evaluate the aim of improving reconstruction using more frames; they do not
replace that aim with conventional frame rejection.

**Stack** and **Batch** align with AutoStakkert-style alignment points, the
only local alignment method: a many-frame reference, a full-strength
alignment-point field and per-point local quality selection. See
[alignment points](docs/alignment-points.md) for the method, the causes of the
earlier soft stacks and the measurements. It works with every Geometry motion
model: with a motion model the reference is derotated and each frame is matched
against it predicted at the frame time. **Alignment point size** in the Capture
tab (CLI `--ap-size`, default 64) is the only alignment setting. Stack
automatically prepares the quality cache, and Batch stacks each capture the same
way with the currently selected settings. This adds alignment and averaging,
without sharpening. The earlier square-patch and circular multiscale methods were
removed once alignment points matched or exceeded AutoStakkert!4; saved jobs and
checkpoints that used them must be restarted.

**Fourier weighting** (on by default; CLI `--no-fourier-weighting` to disable,
`--fourier-power`, default 4) weights frames separately at every spatial
frequency: coarse detail draws on nearly every frame, the finest detail on the
sharpest. Each alignment point splits its frames into local-quality rank bins
accumulated separately; after stacking each bin's transfer and noise are
measured per frequency ring and the bins are recombined. On six Saturn L3
captures it gave 1.1–1.9 times the fine-scale signal-to-noise of the former
50% quality-range stacks, and looked clearly better after sharpening. It
applies with every Geometry motion model as well. See [Fourier weighting](docs/fourier-weighting.md).

Alignment points require cached preprocessing. A capture with no bright,
textured region that fits a point, or fewer than four selected frames, falls back
to global alignment with a warning. The CLI uses alignment points whenever cached
preprocessing is used; `--no-local-alignment` selects global alignment, and
`--no-frame-preselection` disables cached decisions and so local alignment.

Review corrections preserve shifted-edge brightness and per-channel CFA
coverage, reject non-finite frames and unsupported colour modes, validate SER
headers/trailers, and retain calibrated units. Progress counts processed frames,
including rejections. Window close cancels and joins its worker; preview traffic
cannot stall the stack. Checkpoints store arrays and metadata atomically in one
NPZ file (schema 1.1); they are image snapshots; resumable accumulator state is stored separately (see below).
Older split NPZ/JSON checkpoints are rejected. CLI NPZ output includes validity,
units and provenance.

This is a translation baseline using subpixel amplitude correlation and
normalised CFA backprojection followed by nearest-neighbour RGB completion,
plus a W09 geometry-aware baseline for declared field rotation and/or a rigid
oblate globe, and a W10 Saturn layered scene. Field attitude and surface
longitude are separate operators; unseen longitudes are left at zero coverage
rather than filled. Saturn rings are an equatorial annulus with near/far
occlusion that turns with the globe (ring material and spokes), fading to
stationary near the globe's silhouette and shadow. Moved globe light is
compensated for limb darkening (fitted per capture, as WinJUPOS derotation
does). Fitted field rotation is applied only when statistically significant,
so equatorial-mount captures keep a fixed field. CFA parity stays in detector
coordinates under rotation. Freeze-mid-exposure is the default and warns when
limb motion during \(T_{\rm exp}\) is large. The iterative physical raw-CFA inverse solve and production MFBD remain
unqualified. CPU/auto/CUDA translation, CPU geometry and CUDA surface/combined motion support compatible
accumulator resume. Linux process RAM and Torch allocator limits have scoped
checks; neither is a total GUI/process-tree or all-driver-memory guarantee.
Native version-tag build automation covers Linux CPU/CUDA, Windows x64 CPU and
macOS Intel/Apple Silicon CPU. Windows/macOS runtime testing is excluded by the
owner. Independent capture acceptance and refreshed release artifacts remain.
Advanced atmospheric claims stay gated by scientific requalification.

Surface, combined and Saturn motion use CUDA float64 when Auto/GPU selects a supported
device. Globe projection, reference warping and accumulation of mono/RGB/raw
Bayer samples run on the GPU; image and coverage sums stay resident between
frames. Geometry estimation, calibration and final RGB completion remain on CPU,
along with quality scoring and drift acceptance checks. Saturn ring tracking uses
CUDA for field-rotated reference images and normalized linear correlations; the
CPU retains its complete-support, distinct-peak and interpolation-loss checks.
Other drift matching remains on CPU. Both processors are active during a CUDA run;
the backend indicator identifies the reconstruction backend, not every stage.
Saturn's per-frame layer classification,
shadow and moon masks, region-constrained projection, accumulation and globe/ring
coverage run on CUDA. Ring/globe overlap samples retain their observed brightness
and follow globe motion on both CPU and CUDA. Differential spin smoothly fades
to field alignment at both source and destination limbs (smoothstep over viewing
cosine 0–0.4, squared before smoothstep for a continuous first derivative),
retaining ordinary alignment for newly visible limb samples.
Observed pixel footprints are not clipped to fitted silhouettes or shadow edges;
telescope blur naturally crosses those boundaries. Layer coverage describes the
origins of contributions and can overlap. This approximates the foreground
composite without separating ring and globe light. Moon masks and the refusal of
edge-on ring geometry remain. Field-only motion still uses CPU float64.
Local patch alignment is also available for surface, combined and Saturn motion
with cached preprocessing. Up to 64 selected frames build an observed mean in
the best frame's geometry; that template is predicted at each observation time.
Supported, unambiguous patches measure residual seeing rather than planet spin.
The residual deformation is inverted and composed with the geometry before
original mono/RGB/CFA samples are scattered once. CUDA runs also accelerate
template prediction, patch correlations and residual inversion. Weak patches keep global motion.

The runtime shares Bayer conversions, reference-frame drift measurements, FFTs,
and multi-channel interpolation footprints. CPU local correlations use bounded
candidate blocks; CUDA scores only patches eligible for the existing confidence
checks. Image and support predictions share geometry, and Saturn warps omit
ring/shadow classification where only globe motion is needed. Quality scoring,
moon masks, motion guards, frame selection and float64 precision are retained.
The [recorded CPU/CUDA timing and parity checks](results/real-data/runtime-speedups.json)
compare identical samples before and after these changes, including a 129-frame
Saturn CUDA run improving from 30.8 to 13.0 seconds. These are bounded sample
measurements, not full-capture or cross-machine timing guarantees.

Further tuning avoids waking BLAS thread pools for small correlation reductions
and shares CUDA pull coordinates across Bayer signal, masks, demosaic and support.
The [per-process work measurements](results/real-data/owned-runtime-speedups.json)
separate this instance's CPU time from elapsed time under background load. Serial
before/after/after/before replays retained identical outputs; CUDA tracing counted
62% fewer device activities in Bayer backprojection, with 2.5 MiB additional peak
allocation. Whole-run elapsed improvements were smaller and depend on contention.
`tools/benchmark_stack_replay.py` records process CPU and elapsed time for a saved
8-bit RGGB pilot; `tools/benchmark_cuda_pull.py` traces only its own CUDA activities.
Run benchmarks sequentially, separately from tests; neither machine-wide GPU
utilization nor elapsed time measures exclusive work by this instance.

The [September performance audit](docs/performance-audit.md) records further exact-output
improvements: fixed reference and Bayer geometry reuse, reduced GUI transport,
and faster SER timing and preprocessing. Screening uses at most four measurement
workers within the selected thread count and a conservative scratch-memory estimate;
without optional `threadpoolctl`, it remains serial. Its elapsed-time improvement
uses somewhat more total CPU work, as documented in the capture comparisons.

Unavailable CUDA falls back to CPU with a reason in the device report. A failure
during CUDA geometry processing stops the run; it does not silently restart or
mix partial sums. CUDA allocation budgets remain limited to translation mode.
Rates in seconds require measured timestamps or an explicit `--cadence`; duplicate
or reversed timestamps are rejected. Without timing, inferred field motion uses
frame indices and is labelled accordingly. `--reference-epoch` is the exact output
time in seconds from the first frame start. In the GUI, preprocessing defaults
Output epoch to half the first-to-last frame timestamp span, using SER timestamps
or supplied cadence. Manual epochs (including zero) and checkpoint settings are
preserved. The best frame still anchors registration independently. Exposure midpoints affect observed
poses only. Exposure integration beyond the midpoint approximation is unsupported.
`reference_index` selects the disc-fit anchor, while `reference_epoch_s` selects the
output pose. The current prototype assumes a fixed centre and rigid rates;
translation tracking is retained and preprocessing provides surface-spin diagnostics;
unresolved rotation remains explicit. Sparse field-angle
estimates can alias large rotations between sampled frames; use a declared rate
for those captures. Moment-based radius estimates are approximate for textured or
limb-darkened discs, so use a measured radius for surface reconstruction.

Successful interface **Preprocess** applies the calculated geometry, replacing
overrides wherever a calculated value is available. The Geometry tab's
**Use calculated values** button restores all available calculations together,
including the output midpoint and Saturn ring radii. It is greyed out until a
calculated value has been overridden, and disables itself after restoring them.
Reloading a capture's cache retains edits; unavailable measurements are not invented.
Opening another capture, and each Batch capture, starts every Geometry value from its
default and fills in that capture's calculated values: only **Flip pole** and
**Reverse preset rotation direction** carry over.

If preprocessing identifies the opposite pole, use **Flip pole 180° (north / south)**
beside the pole position angle in Geometry. This changes the pole orientation for
the next run while retaining the selected rotation rate. The flip applies to every
calculated pole until it is undone: through Preprocess, Use calculated values, other
captures and Batch. A pole measured only as an axis (from the silhouette or the rings)
first takes the end preprocessing chooses with default settings (pole angle between
−90° and 90°), so a flip means the same whichever end was measured. Clicking again
restores the original orientation. The button stays checked and reads **Pole flipped 180° — Undo flip**
while active, including after restarting the GUI.
Typing a new pole angle clears the indicator and establishes a new starting angle.
It works with measured rates and planet presets.

With **Saturn** selected as the planet or motion model, **Preprocess** measures globe and visible ring radii from
separate boundary gradients in three aligned averages, and prefills the GUI.
This also works with Motion model **None** and local alignment; the ring radii
are retained for a later switch to Saturn motion compensation.
It also estimates field rotation from the timed ring-axis change and globe
flattening from the exposed limb, conditional on viewing latitude. Fresh interface
preprocessing applies those estimates over manual edits. Checkpoint settings are preserved. Re-run preprocessing to obtain these
estimates from an older cache. Clipped, unresolved or inconsistent boundaries
still require manual radii; faint ring material below the noise floor is not
measured. CLI runs accept the measured values through their geometry options.
Signed viewing latitude comes from SER UTC via the cached geocentric lookup,
or `--sub-obs-lat-deg`. Select the Saturn rotation preset for globe spin when
cloud motion is unresolved. Ring inclination sign cannot be recovered from
an ellipse alone. Near-edge-on projected ring bands
are masked, including their overlap with the globe. Transparent foreground-ring
and globe mixtures are excluded because the baseline does not solve their separate
radiances. Samples stay within matching globe, ring, background and shadow regions
at the output epoch. The renderer's shadow attenuation is illustrative, not a
calibrated photometric model.

Saturn results retain `layer_coverage` in worker previews/results and checkpoints.
CLI NPZ files contain `layer_coverage__globe` and `layer_coverage__ring` arrays;
these are spatial sample coverage. Bayer results also retain `cfa_direct_R`,
`cfa_direct_G`, and `cfa_direct_B` layers with the original channel weights;
`validity` describes the completed RGB output.
Moon positions and velocities use the reference detector axes (+x right, +y down)
and then follow field rotation. A moving moon requires known cadence or timestamps.

Local one-shot-colour RGGB `.ser` files may sit in the repository root for
later real-data tests. They are gitignored.

## Run

From the repository root (Python 3 with numpy, scipy, tifffile, pytest).
Capture commands expose CPU/auto/GPU selection. The default per-process thread cap is 32, reduced by
`PLANETRECON_THREADS` or `--threads`; some FFT stages use one thread. Worker counts
are separate limits, not an overall 32-thread budget:

```bash
export PLANETRECON_THREADS=32
export OMP_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32 MKL_NUM_THREADS=32
python3 -m planetrecon probe-device --device auto
python3 -m planetrecon stack --path capture.ser --device auto --out out/stack
python3 -m planetrecon stack --path capture.ser --geometry combined \
  --field-rate-deg-s 0.2 --surface-rate-deg-s 0.03 --radius 80 --flattening 0.065 \
  --out out/stack-geo
python3 -m planetrecon stack --path capture.ser --geometry saturn \
  --radius 80 --flattening 0.098 --sub-obs-lat-deg 20 \
  --ring-inner 95 --ring-outer 180 --surface-rate-deg-s 0.03 \
  --out out/stack-saturn
python3 -m planetrecon gui --path capture.ser
python3 -m planetrecon ser capture.ser
python3 -m pytest tests -q -n 8
python3 -m pytest tests -q --run-slow
```

`pytest tests -q` is the default CPU suite: unit tests and bounded integration.
It does not run `@pytest.mark.slow` convergence jobs, scientific seed families,
or hardware/GPU tests. Pass `--run-slow` / `--run-scientific` / `--run-hardware`
to opt in. Do not put expensive simulations in the default suite. While only
none geometry is in use, the long surface-geometry Fourier-weighting stacks are
`slow` tests, and the known geometry-mode failures listed in
`tests/conftest.py` (`KNOWN_FAILURES`, each with its reason) are skipped;
`--run-known-failures` runs them.

`-n 8` (pytest-xdist, in the `dev` extra) runs the suite in eight worker
processes that share the default thread budget (`tests/conftest.py`); on a
32-thread machine it takes about 1.5 minutes instead of 6. Avoid `-n auto` on a
many-core machine: each worker opens its own CUDA context, and 32 of them
exhaust a 12 GB GPU.

## SER tool

`python3 -m planetrecon ser [capture.ser]` (or the installed `planetrecon-ser`
script, or `./start-ser.sh` from a checkout) starts a separate Qt application
for SER captures only. It reads the capture, measures frame quality and shape
(or reuses a validated `.planetrecon-preprocess.npz` cache beside the capture),
shows the frame quality graph and the frame clicked on it, and
exports the selected frames as a lossless filtered SER. It does not stack.

- **Open SER…** loads an existing cache and displays it without rereading the
  capture; export (and batch processing) validates it first. With no cache,
  frame quality is measured automatically and cached. A cache made with a
  different capture interpretation or calibration is reported and kept;
  **Preprocess** replaces it.
- **Preprocess** measures again. After an input setting changes it first
  checks whether the existing cache still matches and reuses it if so.
- **Frame selection** chooses the green frames and therefore the export:
  the upper part of the capture's quality range, a ranked percentage of
  screened frames, or every score strictly above an absolute quality value.
  The dashed line on the graph is the active cutoff. Shape and validity
  screening applies in every mode.
- **Compensate variable transparency** ranks and screens frames by sharpness
  alone when cloud or haze varies the brightness, as in the stacking window.
- **Frame** (number box and slider) or a click on the graph reads that frame
  directly from the capture, preprocessed or not (up to 1024
  pixels on the long side, nearest-neighbour Bayer colour) using one linear
  display range for the whole capture.
- **Export SER…** copies the selected full frames unchanged, in capture
  order, with their timestamps, as described in
  [Filtered SER export](docs/preprocessing.md#filtered-ser-export).
- **Batch preprocess…** takes several captures and preprocesses each in turn
  with the current settings. A cache that already matches is validated and
  reused; a missing or unmatched cache is measured and replaced.
- **Batch export…** takes several captures and a folder. Each capture is
  preprocessed first when it has no matching cache, then the frames inside
  the current **Frame selection** are written to `<capture stem>_filtered.ser`
  in that folder. Existing outputs are skipped or replaced as chosen once
  before the batch starts.

A batch works through the captures in the window, so each quality graph is
shown as it is processed, and lists one result per capture. A capture that
fails or has no selected frames does not stop the rest; **Cancel** stops the
batch. Double-click a listed capture to open it afterwards.

Caches are shared with the reconstruction application in both directions.
The SER tool measures quality and shape only; it records that geometry was
not estimated, so a later motion-compensated **Stack** in the reconstruction
application preprocesses again while ordinary stacking reuses the cache.
Preferences are stored separately in `PlanetRecon/ser-settings.json`
(`PLANETRECON_SER_SETTINGS_PATH` overrides the location). Frozen bundles
start the tool with `planetrecon ser`.

## Qt capture workflow (W14)

Start `python3 -m planetrecon gui --path capture.ser`, or use **Open capture**.
The GUI saves the last chosen controls, export options and capture path in
`PlanetRecon/settings.json` under the operating system's user configuration
directory (`~/.config/PlanetRecon/settings.json` on Linux). Values restore on
startup, including inactive controls and the distinction between manual and
estimated geometry. Checkpoint paths and Resume are not restored automatically.
Set `PLANETRECON_SETTINGS_PATH` to use a different preferences file.
Startup does not reopen the previous capture. **Open capture** (or an explicit
`--path`) automatically loads the preview and any existing preprocessing for
display. Opening never runs the full pixel check: a cache whose file-metadata
record no longer matches is shown as loaded but not validated, and **Stack**
(or SER export) validates it before use. Within the desktop session, Stack reuses
a validation while the capture, interpretation, calibration and cache remain unchanged.
Untick **Validate preprocessing cache** to skip that pixel check too: such a cache is
trusted on its header, timestamps and calibration, and results record it as unverified
(see [preprocessing](docs/preprocessing.md)).

Selecting several captures of one target in **Open capture** opens them as a
**capture set** (`*.planetrecon-set`, also `python3 -m planetrecon capture-set`):
their frames are derotated into one stack at the set's midpoint, after each capture's
base orientation on the detector is matched to the reference capture. See
[capture sets](docs/capture-sets.md).

The **Run** button has been retired in favour of **Stack**, which enables cached
screening and local alignment and honours the selected Geometry motion model.
**Stack** validates the capture's preprocessing cache and automatically preprocesses
if it is missing, stale or unusable, then stacks with the resulting prefills.
Motion runs also refresh geometry estimates when needed; unresolved required
geometry still prevents stacking. **Preprocess** remains available separately.
Checkpoint resumes retain their exact settings and do not rebuild caches.

**Stack** first asks where to save the image, then saves the completed stack there
by itself, so a long stack can run unattended. Cancelling the prompt starts nothing.
Keep the suggested name (`<capture stem>-planetrecon`) and the finished stack's
frames, quality, SNR and output time are added to it as for **Batch…** below, with a
numeric suffix rather than replacing a file. Any other name is used exactly. Choosing
an existing file asks before replacing it; declining asks for another location, and an
agreed file is kept until the completed image takes its place. Unusable destinations
and export settings are refused before stacking. If the save itself fails (a full disk,
or a file created there meanwhile), another location is asked for. A stack that is
cancelled or fails is not saved; use an accumulator checkpoint to continue one later.

**Compensate variable transparency** (default off; `--transparency-compensation`)
is for captures through passing cloud or haze. By default a frame dimmed by cloud
scores lower, as its signal-to-noise ratio is lower. With the option, frame
quality is the disc's sharpness less its measured photon and read noise, per
squared disc brightness (down to half the capture median), so screening,
selection and weights follow seeing rather than transparency. Frames are still
summed as recorded (motion stacking divides each frame by its transparency and
weights it by it, whether or not the option is on; docs/motion-stacking.md).
Caches made before the brightness and noise measurements
are preprocessed again when the option is on. The quality graph's **Disc
brightness** overlay shows the transparency; see `docs/preprocessing.md`.

**Stack moons separately** (default on; `--no-moon-stacking` to disable) finds
moons clear of the planet's glow and stacks each on its own position. Seeing tilts
moons tens of arcseconds from the planet differently from the planet, and they drift
along their orbits, so registered with the planet they blur to about twice their size.
Each moon follows its orbital drift and as much of its measured tilt as its brightness
allows; a moon too faint to measure borrows brighter neighbours' tilt instead of
following its own noise. Moons in the glow of the planet or rings keep the planet's
alignment. With a motion model (Field, Surface, Combined, Saturn) each frame is placed as
the model places the sky, field turn and camera drift included; see `docs/moons.md`.

**Centre the target** (default on; `--no-centre-target` to disable) puts every stack's
centre of brightness at the centre of the frame
or stacking region, whichever reference frame is used, with no extra resampling. The output
keeps its size, so a target moved far leaves out part of one side of the frame, with a
warning. Turn it off for captures framed off centre on purpose: the target then stays
where the reference frame or motion model's output pose has it. See [centring](docs/centring.md).

**Drizzle** (`--drizzle`, 1.0 to 3.0 in steps of 0.1; 1.0, the default, is off) drops each
recorded sample once onto an output grid that many times finer than the capture. It can
recover detail from undersampled captures whose frames move by fractions of a pixel, but
needs many frames: pixels no sample reaches stay missing, with a warning. Time and memory
grow with the square of the scale. All other settings stay in capture pixels. See
[drizzle](docs/drizzle.md).

**Stacking region** stacks only part of the detector. Drag a box on the **Input** view
(the whole first frame); drag inside it to move it and its edges or corners to resize it.
It snaps to even pixels, so a colour filter pattern is unchanged. **Whole frame** clears
it, and **Recentre** moves it back to the centre of the frame at the same size. Typing its width, height in the Capture tab centres it on the frame, to the nearest
even pixel; typed before a capture is open, it is centred on the one opened, and Batch
centres it on each capture. The Capture tab and the Input view report the offset of the
box's centre from the frame's (x, y, right and down positive). A dragged box keeps that
offset on a capture with another frame size, as far as it fits; a region larger than
the frame is refused. `preprocess` and `stack` take the window itself, from its top-left
pixel, as `--region X,Y,W,H`, as do cache names and result metadata. Preprocessing, geometry, moons and the
stack then use the region alone and the result is its size. Each region has its own
preprocessing cache (`<capture>.region-X-Y-WxH.planetrecon-preprocess.npz`), so the
whole-frame cache stays valid. Positions such as the centre are in the region's pixels;
entered positions move with the region's origin when it changes. Calibration tables stay
whole-detector and are cut to the region. A capture set applies the region to every capture.

A finished stack reports its **stack quality** under the result (and in the
command-line output, beneath each capture in the batch queue, and the result
provenance as `stack_quality`):

- frames stacked out of those screened, the weighting (linear quality, or the Fourier weighting power),
  and the **effective frame count** (Σw)²/Σw² — the number of equally weighted
  frames giving the same noise reduction. With alignment points every point
  stacks its own best frames, so frames, effective frames and quality are
  reported per point (median, minimum and maximum across points);
- the mean and weighted mean cached quality of the stacked frames, beside the
  mean of all screened frames;
- an **estimated SNR**: single-frame SNR × √(effective frames). The single-frame
  noise is a robust second-difference estimate over the bright target in up to
  eight calibrated stacked frames (same-colour samples for Bayer captures), and
  the signal is the target's mean above the background. Registration
  interpolation smoothing is not counted, so it describes uncorrelated noise per
  detector pixel. Use it to compare stacks of the same capture with different
  frame selections.

**Batch…** selects multiple captures and an output folder, then processes and
saves them sequentially using the current processing and export settings.
Each capture gets its own cache, automatic geometry and midpoint; manually
entered overrides apply to every capture. Filename-based planet selection follows
each file unless a planet was chosen manually. Batch jobs start fresh without
accumulator checkpoints. Output names use `<capture stem>-planetrecon-n<frames>-q<quality>-snr<SNR>.tif`
(or `.png`), from the stack quality: frames stacked (per alignment point when
used), weighted mean quality and estimated SNR, e.g.
`jupiter-planetrecon-n2105-q1.215-snr1015.tif`. Numeric suffixes preserve existing
files and distinguish duplicate names. A WinJUPOS time in the capture name
(`YYYY-MM-DD-HHMM_T`, the capture midpoint as FireCapture writes it) moves to the
output epoch when a motion model's epoch is away from the midpoint: the SER's
UTC at that epoch, truncated to tenths of a minute (or the named time shifted by
the offset without SER UTC). **Stack** names its image the same way when its
suggested name is kept.

If a GPU fault stops a job — for example `CUDA error: the launch timed out`, raised
when the display driver's watchdog (about 7 s on a GPU that also drives the
desktop) stops a stalled GPU — the desktop restarts that job once in a new worker,
because the failed worker's device context cannot recover. The result's warnings
and the batch queue note the recovery; a second fault in the same request fails
it as before. Memory exhaustion is not retried.
Blank export levels are fitted to each final result. The queue lists saved outputs
and failures, continues after individual failures, and stops on cancellation.

**Inspect input** reads metadata and a bounded raw preview in an owned process.
CFA inputs show labelled nearest-neighbour RGB previews; reconstruction still uses raw samples.
The four settings tabs expose:

- **Capture:** CPU/Auto/GPU, 1–32 CPU threads, batch size, Bayer and byte-order
  overrides, rejection, reference frame, cadence and exposure.
- **Calibration:** bias/dark/flat `.npy` tables matching the entire raw frame shape,
  optional gain and saturation threshold, and read-noise metadata. Dark tables
  must already be exposure-scaled. Flat tables must be finite and positive;
  flat correction retains the existing median normalization. No broadcasting is
  allowed. Gain converts ADU to electrons; missing gain retains approximate noise.
  Read noise is recorded, but does not introduce a detector-noise likelihood into
  the baseline. CLI stack exposes `--bias`, `--dark`, `--flat`, `--gain`,
  `--read-noise` and `--saturate` with the same engine behavior.
- **Geometry:** motion model, field/surface rates, fixed centre, globe radius and
  flattening, orientation and reference epoch. Angles/rates are shown in degrees;
  radii and positions stay in pixels. Blank optional values retain engine defaults.
- **Saturn:** ring radii/transmission, illumination and moon masks. Preprocessing
  can supply resolved globe/ring radii; viewing latitude uses SER UTC or an override.

Stack uses an owned process. Controls lock while processing; progress distinguishes
unknown pose-estimation work from accumulation and reaches 100% only on completion.
The UI receives at most one unacknowledged full-resolution snapshot at a time,
with a bounded event queue. Result, input, coverage, validity and named Saturn
layer views support channel selection, preview zoom and scrollbar panning. The
preview histogram reports display clipping and sample support; magenta identifies
missing colour support. Coverage is accumulation weight, not calibrated uncertainty.
The display stretch is fitted once at the first result and stays fixed until
**Fit levels** or manual changes. Display operations never modify result arrays.

**Stack** saves its completed full-resolution result through W13, in the format and
with the options below the image, which are fixed once its destination is chosen.
Linear, normalized TIFF32 is the default, using the export black/white boxes, or the
display levels fitted to the completed stack where a box is blank (both, if a level
typed alone lies beyond the fitted other one). TIFF32_raw preserves
original camera units. Integer output requires fixed black/white levels; optional gamma explicitly selects a display
rendering. Existing images require confirmation. Saving runs on a separate encoder
thread and reports actual clipped/invalid pixel counts; another run can start when it
ends. An error or cancellation preserves the last usable image on screen and its
source identity. Stale job identities/sequences are
ignored. Cancel processing is nonblocking and terminates only the owned worker
if cooperative cancellation does not finish within the grace period.

Window close joins the processing worker and cancels an active save before its
publication. A save already inside an encoder must return before the window closes;
large or slow disk writes can delay that step. This is bounded-prototype workflow
validation, not a promise for arbitrary capture sizes: resource limits have a declared scope and large-input and independent-capture
acceptance remain incomplete; Windows/macOS runtime testing is excluded.
A bounded local check with 32 busy CPU processes recorded an 82 ms maximum Qt
heartbeat gap; latency depends on hardware, frame size and processing stage.

Run the repeatable GUI/worker/save smoke from source or a frozen executable:

```bash
QT_QPA_PLATFORM=offscreen python3 -m planetrecon gui-smoke --out /tmp/planetrecon-gui-check
QT_QPA_PLATFORM=offscreen dist/planetrecon/planetrecon gui-smoke --out /tmp/planetrecon-gui-check
```

Each invocation uses a fresh directory containing a tiny Bayer SER, float TIFF,
metadata, a window screenshot and `smoke.json`. It cancels, restarts, resumes and saves a
stack of a small disc, and verifies that every missing Bayer colour sample was completed
and that the saved float values scale back to the result. This local Linux smoke does not certify clean target
systems or Windows/macOS builds. W15 large-input/AVI work is the next independent
application step; W02/W03 scientific qualification remains outstanding.

## Scientific export (W13)

Export uses the floating linear result at full resolution. Choose `png16`,
`tiff16`, `tiff32` or `tiff32_raw`; all support mono and RGB. TIFF32 uses IEEE
float32 values scaled linearly so editors such as GIMP interpret black as 0 and
white as 1. The GUI uses export levels, falling back to current display levels.
The CLI/API defaults to black 0 and white 1.43 times the maximum valid sample,
capped at the capture's nominal range (including gain when in electrons).
One scale is shared across RGB. Float values are not clipped: negatives and HDR
values above one are retained, with an inverse mapping in TIFF/JSON metadata:
`original = stored * (white - black) + black` (within float32 rounding).

Normalized float TIFF embeds an sRGB display profile (D65 gray with the same
transfer curve for mono), matching the preview's interpretation of scaled
samples as display levels. This prevents GIMP from brightening midtones as it
would with a linear-light profile. It assigns a viewing convention without
baking a gamma curve into the samples; it is not camera colour calibration or
a claim that the file is scene-linear sRGB. Metadata distinguishes this display
interpretation from the reversible numerical mapping. Use `tiff32_raw` to preserve
original camera units without normalization or an editing profile. Raw files can
appear overexposed in editors expecting a 0–1 display range. Original result
snapshots keep their original units in either case. Finite stored values outside
float32 range are rejected. No resampling or sharpening is applied.

```bash
python3 -m planetrecon stack --path capture.ser --device cpu --out out/stack \
  --export png16 --black 0 --white 65535 --checkpoint out/live.npz
python3 -m planetrecon export --path out/stack/stack.npz --out out/linear.tif
python3 -m planetrecon export --path out/stack/stack.npz --out out/raw-units.tif --encoding tiff32_raw
python3 -m planetrecon export --path out/live.npz --out out/intermediate.tif \
  --encoding tiff16 --black 0 --white 4095
```

Integer export requires explicit black/white levels in result units, shared by
all channels: clip to that interval, map to 0–65535, then round to nearest with
half values upward. Metadata and CLI output report clipped sample/pixel counts.
There is no automatic percentile or per-channel scaling. Optional
`--display-gamma 2.2` labels an integer export **display-rendered** and applies
power `1/2.2` after mapping. This does not convert camera RGB to sRGB or assign
colour primaries. PNG records the transfer in its gAMA chunk; TIFF records it
in ImageDescription. Linear output is the default.

Invalid, non-finite or zero-coverage samples become NaN in float TIFF and zero
in integer output. The effective validity mask distinguishes invalid zeros from
real black pixels. The image file is a single TIFF/PNG page so ordinary viewers
are not asked to convert extra 64-bit coverage planes. An optional debug coverage
TIFF (`image.tif.<id>.coverage.tif`, off by default; `--coverage-tif` or the GUI
**Coverage TIFF** box) holds uint8 validity, float64 coverage, then named
spatial layer coverage. Replicated RGB mask planes are stored spatially.
Coverage means accumulation weight, not calibrated uncertainty. RGB validity remains
per channel when the channels actually differ.

The image embeds JSON metadata and names an immutable generation-specific JSON
sidecar (`image.tif.<id>.json`) plus the coverage TIFF when written. Keep these companions
with the image. The sidecar includes an image SHA256. TIFF ImageDescription starts
with `PlanetRecon` then JSON, and the JSON uses `image_shape` rather than a top-level
`shape` key, so tifffile does not treat the file as a shaped series.
Metadata retains units, reference epoch, completion state, frame counts,
CFA/source interpretation, calibration identities, geometry, settings and device
precision. Large input identities use size, mtime and hashes of the first/last
64 KiB, explicitly **not** full-file checksums.

Files are staged beside the destination and flushed before publication. The
image is published atomically only after its companions exist. Existing image
paths require `--overwrite`; a failed save leaves the existing image and the
in-memory result intact. Process interruption may leave unreferenced staging or
companion files, and overwrites retain old companions for readers of the previous
generation. These unused files may be removed once no image references them.
Power-loss durability depends on the filesystem; this is not a multi-file disk
transaction.

`--checkpoint` atomically updates a full-resolution NPZ after each batch. Export
can read that snapshot while stacking continues, with `incomplete` and frame
counts recorded. New worker checkpoints are also exportable. Older NPZs without
result metadata are rejected for export rather than assigned guessed units or
completion state. CLI stack snapshots retain the earlier analysis array keys.
W14 GUI save controls retain full-resolution results; Qt's downsampled display is not an export source.

PNG uses the bundled dedicated 16-bit writer and zlib. TIFF uses `tifffile`
without compression, avoiding extra codec runtimes. Run the local Linux package
smoke after building:

```bash
python3 -m PyInstaller packaging/planetrecon-linux.spec
python3 packaging/smoke_export.py dist/planetrecon/planetrecon
```

The smoke checks all six mono/RGB encodings; it does not qualify clean-system,
Windows or macOS releases.

### WinJUPOS measurements

**WinJUPOS .ims with stack** also saves WinJUPOS image measurements beside each
stacked image, as `<image name>.ims` (version 14). An existing `.ims` is never
replaced; a number is added instead. The centre and equatorial radius are measured
on the stack itself, as is Saturn's ring axis; the Geometry pole angle chooses
Saturn's north end. Other planets use that pole angle directly. The save message
says so if it is 0 and was not measured, or differs from preprocessing's axis. The time is the
output epoch with a motion model, otherwise the capture midpoint, from the capture's
UTC timestamps or else the time in its name. If the disc cannot be measured, the
image is still saved and the reason is shown.

**Save .ims from preprocessing…** needs no stack: it saves the cached geometry at
the capture midpoint. Its centre is in whole-frame capture pixels and its image path
is the capture, so do not use it for a stacked image, which is centred differently.

Seeing moves a limb-darkened edge inwards, so the radius can be slightly small (about
1.1 px on a synthetic 70 px disc blurred by 2.5 px). It has not been checked against
an independent measurement of a real planet, so check the outline in WinJUPOS.

Both need a planet preset. Names like `date-time-observer-info` supply the observer
and image info. The optional site is longitude, latitude (east and north positive);
blank writes 0, 0. Linux paths are written as Wine's `Z:` drive. The colour channel
is always Color, and the central meridians are left to WinJUPOS. The format is
unpublished: the encoder reproduces 312 WinJUPOS-written derotation files (Saturn,
Jupiter, Mars and Venus) byte for byte, except for a blank text field. Mercury's
number comes from another WinJUPOS file; the Uranus and Neptune numbers are inferred
and unchecked.
