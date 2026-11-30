# Centring

**Centre the target** (`--centre-target`, `ReconstructionConfig(centre_target=True)`;
on by default) puts every stack's centre of brightness (centre of gravity) at the centre of
the frame, or of the stacking region. Frames register to one reference frame, and that
frame's seeing and tracking used to decide where the target lay, so stacks of one target
differed by pixels.

Turn it off (`--no-centre-target`) for captures framed off centre on purpose, such as a
planet to one side of its moons. The stack then stays on the uncentred grid (the reference
frame's, or the motion model's output pose), and no pilot stack is made. Stacks of one
target can again differ in position by pixels. A checkpoint resumes only with the setting
it was made with; centred checkpoints from before the option still resume.

## What is measured

The centre is the brightness centroid of the largest connected region above 15% of the
target's contrast over the sky, the threshold frame screening uses. Brightness counts
from zero at the threshold, so sky, halo noise and pixels flickering across the threshold
have little effect. Detached moons have none. Colour stacks use 0.25 R + 0.5 G + 0.25 B, so
atmospheric dispersion leaves the colour image centred, not green alone.

This is the centre of light, not of the globe: a phase, a bright ring ansa or a different
filter moves it relative to the limb.

## How it is applied

The grid is centred before any frame is stacked, and samples are deposited straight onto
it. Centring never resamples an image.

1. With alignment points, the template is placed at the centre by the resampling that
   already fixed its origin. With a motion model the output pose moves instead. Points,
   local weights and moons follow.
2. A pilot stack of up to 256 selected frames, spread through the capture, is contributed
   as the stack's own frames are: the same local warps, weights and colours. The grid
   moves by what remains. Without alignment points this step does all the centring.

Each colour is smoothed by its samples' own weights before it is measured. Filling missing
Bayer colours from their neighbours first, as the finished image does, would bias the centre
by up to 0.58 px when the frames barely move.

The pilot is needed because alignment points moved the stack's light 0.1-0.2 px from the
template's, differently for each capture. It is discarded once measured. Unscreened Saturn
stacks weight its frames equally.

**Maximum shift** still limits each frame's distance from the reference frame, so a target
far from the centre loses no frames. A checkpoint records the grid, so a resumed stack
continues on it; checkpoints made before centring are refused.

## Limits

- The output keeps its size, so moving the target leaves out a strip on one side and leaves
  an uncovered strip on the other, shown as missing coverage. A moon in the strip left out is
  not in the result. A move over 10% of the frame's width or height gives the
  `centring_moved_far` warning.
- A target that reaches the frame edge, or no clear target, keeps the reference frame's
  position, with a `centring_skipped` warning. The Moon preset (surface fills frame) is
  never centred.

Provenance (`centring`) records the offset from the uncentred grid and `residual_px`, the
finished image's remaining distance from the centre.

## Measurements

1,200-frame excerpts of eight captures (Jupiter, Saturn and Mars; colour and mono) were
each stacked from two reference frames, on the GPU without a motion model:

| | Before | After |
|---|---|---|
| Distance from the centre, per axis | up to 5.8 px | at most 0.023 px |
| Difference between the two reference frames, per axis | up to 2.2 px | at most 0.008 px |

Template placement alone left up to 0.22 px. Centring added 0.1-1.2 s to these stacks.
With a motion model and alignment points on the GPU, the pilot added up to about 9 s. Its
time on the CPU was not measured separately. Field, Surface and Saturn excerpts finished
within 0.023 px on the GPU. Full captures were not stacked for these measurements.
