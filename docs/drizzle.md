# Drizzle

**Drizzle** (`--drizzle`, `ReconstructionConfig(drizzle=1.0)`) is the output scale, from 1.0
to 3.0 in steps of 0.1. 1.0 is off and gives the ordinary stack. At scale s a w x h capture,
or stacking region, gives a round(w s) x round(h s) stack with the same centre.

## Method

Each recorded sample is a square drop one output pixel wide (1/s of a capture pixel). It is
shared among the output pixels it overlaps, and the sums are divided by the summed overlaps,
so brightness does not change with the scale. These are bilinear weights on the output grid;
at scale 1 they are the ordinary stack's. Bayer samples are dropped at their own colour's
sites, never demosaiced. Samples are placed once and no image is enlarged afterwards.

- **Without a motion model** each output pixel gathers the samples whose drops overlap it,
  through the global shift and the alignment-point field interpolated at that pixel
  (`pipeline/drizzle.py`; torch and Triton equivalents on the GPU).
- **With a motion model** each sample's mapped position is scaled and the sample scattered
  onto the output grid. Saturn's layer coverage has output pixels too.

Registration, geometry, alignment point size, maximum shift, centring offsets and the
stacking region stay in capture pixels. Local-quality footprints are evaluated at output
pixels. Moon windows are accumulated on the finer grid: moon positions in the provenance are
output pixels, and moon widths capture pixels.

Fourier weighting's rings stay 0.01 cycles per capture pixel apart and extend to the finer
grid's Nyquist frequency. Each rank bin needs s² times as many frames, because every frame
reaches fewer output pixels, so a short capture has fewer bins. A bin half may miss up to 1%
of the target.

## Limits

- Drizzle can recover detail only when the capture undersamples the telescope's image and
  frames move by fractions of a pixel. Otherwise it only enlarges the stack. Either way each
  output pixel holds fewer samples, so it is noisier. The reported SNR is still per capture
  pixel.
- Output pixels no sample reached stay missing. Where coverage is at least half its typical
  level they are counted in the provenance (`drizzle.gap_pixels`) and give the `drizzle_gaps`
  warning; the frames' ragged outer border is not counted. A missing Bayer colour is still
  filled only from the next output pixel.
- Time and memory grow with s², and Fourier weighting also combines up to s times as many
  rings. Drizzled sums expected to need over 80% of the RAM, or of the process limit if that
  is lower, are refused before stacking.
- Drizzled sums that need over half of the free GPU memory stay in RAM. Without a motion
  model the GPU still resamples each frame. With one, frames are added on the CPU, with the
  `drizzle_on_cpu` warning.
- A checkpoint resumes only at its own scale. Checkpoints from before the option resume at 1.0.
