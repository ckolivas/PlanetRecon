# Current implementation and qualification status

Updated 2026-09-09. This matrix supersedes current-status wording in the historical
R10 roadmap; archived experiments and their original decisions remain unchanged.
Latest complete regression: 1,039 passed, 77 skipped. Optional quality-range and
frame-count selection pass all 35 focused tests with CUDA enabled, including colour,
geometry, cache reuse and resume checks. Recorded SER exposure has 21 new
controls covering parsing, automatic/manual timing, GUI updates and exact resume.
Optional local patch alignment passes 30 focused controls with CUDA enabled,
including blur/brightness invariance, ambiguity/fold fallback, colour and exact resume.
The new projection solver
and cropped-FFT controls also pass with CUDA enabled (19 and 40 tests respectively).

Application image goal: improve reconstruction using more frames. Optional
**Quality range** selection at 50% uses the strict capture worst/best midpoint;
**Frame count** retains the earlier ranked-count option. New GUI and CLI runs
default to local patch alignment and **Quality range, 50%**, following user testing.
Choose 100% to use all screened frames. The GUI displays actual counts and reuses the cache.

The earlier [unsharpened Jupiter comparison](../results/real-data/jupiter-best-percent.json)
used frame counts: 50% reduced matched RMS from 0.5310% to 0.5035%, while fine-detail
correlation slightly decreased. The new [quality-range midpoint comparison](../results/real-data/jupiter-quality-range.json)
retains 1,645/3,749 frames (43.88% of the capture after screening), with RMS 0.5043%
and fine-detail correlation 0.96124 versus all-screened 0.96187. Different estimators
need not reproduce AutoStakkert's retained percentage. These are comparison
controls, not evidence that the more-frame reconstruction goal has been achieved.
The [disjoint-template gradient pilot](../results/real-data/jupiter-template-pilot.json)
regressed and remains rejected. A different normalized patch matcher now has
[successful paired 128/512/full-capture comparisons](../results/real-data/jupiter-local-alignment.json).
The final application retains all 3,341 screened Jupiter frames: RMS falls from
0.005310286 to 0.005297227 (0.246% relative improvement), and fine-detail correlation
rises from 0.9618749 to 0.9636698. No sharpening or extra frame rejection is used.
Local patch alignment is always used by GUI Stack and available from the CLI for Motion model
none. It uses a cleaner template anchored to the best selected frame, rejects
ambiguous texture and falls back globally for coordinate folds. The improvement
is modest and processing is slower; local alignment is now the new-run default
following the user comparison with the upper 50% quality range.

The [matched local midpoint comparison](../results/real-data/jupiter-local-midpoint.json)
retains 1,645 frames with the same source, template and anchor. It lowers RMS to
0.00513695 but reduces fine-detail correlation to 0.961536. This historical comparison did not change defaults at the time.
The [first local-energy weighting hypothesis](../results/real-data/jupiter-local-quality-pilot.json)
passes stylized spatial-blur controls but fails to show a useful paired Jupiter
gain: about 0.011% lower RMS and lower fine-detail correlation. It remains a private
prototype, not an application feature. Detector-noise contributions to its quality
measure are the next question to investigate.

SER capture-settings headers now supply exposure automatically (Jupiter 20 ms;
Mars 3 ms; local Saturn 13–33 ms). Blank Exposure uses metadata; manual seconds
override it, including zero. Geometry preprocessing and midpoint poses use the
effective value, with its origin retained in output provenance.

| Area | Implemented | Qualification / remaining work |
|---|---|---|
| Capture baseline | SER/native AVI, mono/RGB/raw CFA output, translation, nearest-neighbour colour previews; optional quality-range/count selection and normalized local patch alignment in GUI/CLI | Independent nights/cameras and matched conventional-stack comparisons remain |
| Preprocessing | Separate optional cache, quality/shape exclusions, best retained reference, SER duration, apparent flattening, geometry hints | Spin may be unresolved; apparent flattening alone is not intrinsic shape |
| Geometry | Field and surface motion, Saturn globe/rings, coverage, CPU resume | Physical inference and combined atmospheric/geometry accuracy remain experimental |
| GUI/export | Updated per-run controls, tooltips, cancel/resume, PNG16/TIFF16/float32 and provenance | Full independent capture workflow and refreshed bundle acceptance remain |
| Compute/resources | Local RTX 5070 venv support, CPU/CUDA translation, scoped Linux RAM/Torch allocator limits, recovery | Shared CPU/CUDA operators pass all 500-frame parity; bounded parallel independent CPU verification is qualified; full reconstruction performance and production integration remain |
| Releases | Five native GitHub tag-build targets, Linux local CPU/CUDA packaging | Refresh artifacts; owner license/signing decisions for publication; Windows/macOS runtime tests excluded |
| Capture interpretation | IR642 Mars and L3 Mars are both OSC RGGB | True mono Mars and further independent captures still need sourcing and permission records |

Independent-data preparation: [seven-capture intake](../results/real-data/README.md)
records whole-file hashes and unknown permissions without publishing pixels or
private paths. Three mono Saturn files are available. OSC Saturn and both OSC
Mars files contain duplicate timestamps; valid motion timing remains unresolved
for those captures. Camera/night independence and true mono Mars are still missing.
All 64 sampled equal-timestamp pairs per affected capture had different raw
pixels; those bounded checks neither recover cadence nor justify frame deletion.
Remaining sequence: [development plan](development-plan.md).
