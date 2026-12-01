"""Command-line entry points: stacking, preprocessing, capture sets, export and the GUI."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from planetrecon.runtime import apply_thread_limits



def main(argv: list[str] | None = None) -> int:
    if argv is None and getattr(sys, "frozen", False) and len(sys.argv) == 1:
        argv = ["gui"]
    parser = argparse.ArgumentParser(
        prog="planetrecon",
        description="PlanetRecon planetary capture stacking",
    )
    from planetrecon import __version__
    parser.add_argument('--version', action='version', version=f'PlanetRecon {__version__}')
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help=(
            "CPU BLAS/FFT thread cap (default: PLANETRECON_THREADS or 32). "
            "GPU is used only after a live operator probe succeeds."
        ),
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    st = sub.add_parser("stack", help="stack a SER or AVI capture, or a capture set")
    st.add_argument("--path", type=Path, required=True)
    st.add_argument("--out", type=Path, default=Path("out/stack"))
    st.add_argument("--export", choices=("png16", "tiff16", "tiff32", "tiff32_raw"), default=None,
                    help="also save a scientific image in the output directory")
    st.add_argument("--checkpoint", type=Path, default=None,
                    help="atomically update a full-resolution NPZ snapshot after each batch")
    st.add_argument("--resume", type=Path, help="resume baseline/geometry accumulator state with matching configuration")
    st.add_argument("--state-checkpoint", type=Path, help="atomically save resumable accumulator state (translation stacks: at most once a minute, on cancellation and at the end)")
    st.add_argument("--device", choices=("cpu", "auto", "gpu"), default="auto")
    st.add_argument("--batch", type=int, default=32)
    st.add_argument('--preprocessing-cache', type=Path, help='read a specific preprocessing cache (default: beside capture)')
    st.add_argument('--no-cache-validation', action='store_true',
                    help='trust a preprocessing cache whose header, frame count, timestamps and calibration match, without reading the whole capture to hash its pixels when its file record (size, times) changed; the result records the cache as unverified')
    st.add_argument('--no-frame-preselection', action='store_true',
                    help='ignore cached quality/shape decisions for this run')
    st.add_argument('--stack-percent', type=int, default=100,
                    help='upper quality-range or ranked frame-count percentage (1-100; default 100, with Fourier '
                         'weighting deciding how much each frame contributes at each scale); 100 keeps all screened frames; below 100 requires preprocessing; ignored with --no-frame-preselection')
    st.add_argument('--transparency-compensation', action=argparse.BooleanOptionalAction, default=False,
                    help='rank, screen and weight frames by sharpness alone when cloud or haze varies the brightness: '
                         'preprocessing quality less its noise, per squared disc brightness (default off: dimmer frames rank lower)')
    st.add_argument('--moon-stacking', action=argparse.BooleanOptionalAction, default=True,
                    help='register and stack moons clear of the planet\'s glow on their own positions, which follow '
                         'their seeing tilt and orbital drift (default); --no-moon-stacking leaves them registered '
                         'with the planet')
    st.add_argument('--centre-target', action=argparse.BooleanOptionalAction, default=True,
                    help='put the target\'s centre of brightness at the centre of the frame or stacking region '
                         '(default); --no-centre-target keeps the target where the capture has it')
    st.add_argument('--drizzle', type=float, default=1.0,
                    help='output scale, 1.0-3.0 in steps of 0.1 (default 1.0, off): drop samples onto a grid '
                         'this many times finer than the capture')
    st.add_argument('--normalise-brightness', action=argparse.BooleanOptionalAction, default=False,
                    help='apply one output gain so the stack peak reaches the requested full-scale percentage')
    st.add_argument('--normalise-percent', type=int, default=70,
                    help='normalised stack peak as a percentage of capture full scale (1-100; default 70)')
    st.add_argument('--local-alignment', action=argparse.BooleanOptionalAction, default=None,
                    help='AutoStakkert-style alignment points with a many-frame reference and local quality '
                         '(default with cached preprocessing); --no-local-alignment uses global alignment only')
    st.add_argument('--ap-size', type=int, default=64,
                    help='alignment point width/height in pixels (16-256; default 64); spacing is half the size')
    st.add_argument('--fourier-weighting', action=argparse.BooleanOptionalAction, default=True,
                    help='frequency-domain lucky imaging (default with alignment points, with or without a motion model): each '
                         'alignment point splits its frames into local-quality rank bins weighted separately at every '
                         'spatial frequency from their measured transfer; --no-fourier-weighting uses one weight per frame')
    st.add_argument('--fourier-power', type=float, default=4.0,
                    help='Fourier weighting exponent on each bin transfer (0.25-8; default 4); 1 gives the best '
                         'signal-to-noise at every scale, larger values favour the sharpest frames at fine scales')
    st.add_argument('--selection-mode', choices=('quality_range', 'frame_count'), default='quality_range',
                    help='quality_range: 50 keeps scores above (capture best + worst)/2; frame_count: ranked percentage of screened frames')
    st.add_argument("--cuda-memory-mib", type=int, help="CUDA tensor allocator cap in MiB; excludes driver/library memory")
    st.add_argument("--cpu-memory-mib", type=int, help="Linux CPU process address-space cap in MiB, including mapped libraries")
    st.add_argument("--region", default=None, help="stack only this detector window: x,y,width,height in pixels (even x,y for colour); its own preprocessing cache")
    st.add_argument("--bayer", "--color", default=None, help="raw colour override: mono or a Bayer pattern such as RGGB")
    for name in ("bias", "dark", "flat"):
        st.add_argument(f"--{name}", default=None, help=f"detector-shape {name} NPY table")
    st.add_argument("--gain", type=float, default=None, help="electrons per ADU")
    st.add_argument("--read-noise", type=float, default=None, help="read noise in electrons (metadata)")
    st.add_argument("--saturate", type=float, default=None, help="saturation threshold in raw ADU")
    st.add_argument(
        "--geometry",
        choices=("none", "field", "surface", "combined", "saturn"),
        default="none",
        help="none=translation; field=field rotation; surface=globe spin; combined=globe spin and field "
             "rotation; saturn=globe spin, rings and field rotation (--surface-rate-deg-s 0 for rings and "
             "field rotation alone)",
    )
    st.add_argument("--field-rate-deg-s", type=float, default=None)
    st.add_argument("--surface-rate-deg-s", type=float, default=None)
    from planetrecon.geometry.rotation import PRESETS
    st.add_argument('--rotation-planet', choices=PRESETS, default=None,
                    help='use a published sidereal rotation preset unless a surface rate is supplied; '
                         "'moon': the surface fills the frame (whole-frame screening, motion model none)")
    st.add_argument('--reverse-rotation', action='store_true', help='reverse the apparent direction of the planet preset')
    st.add_argument('--limb-darkening-power', type=float, default=None,
                    help='exponent p of the limb darkening mu**p compensated as globe light moves '
                         '(default: fitted per capture; 0 disables)')
    st.add_argument("--field-angle0-deg", type=float, default=0.0)
    st.add_argument("--flattening", type=float, default=0.0)
    st.add_argument("--radius", type=float, default=None, help="equatorial radius in pixels")
    st.add_argument("--center-x", type=float, default=None, help="disc centre x in detector pixel-centre coordinates")
    st.add_argument("--center-y", type=float, default=None, help="disc centre y in detector pixel-centre coordinates")
    st.add_argument("--pole-pa-deg", type=float, default=0.0)
    st.add_argument("--sub-obs-lat-deg", type=float, default=None,
                    help="planet-facing latitude override; blank uses geocentric ephemeris at SER UTC for Saturn or selected planet")
    st.add_argument("--sub-obs-lon-deg", type=float, default=0.0)
    st.add_argument("--exposure", type=float, default=None, help="integration time in seconds (default: recorded metadata; 0 disables midpoint offset)")
    st.add_argument("--cadence", type=float, default=None, help="seconds between frame starts")
    st.add_argument("--reference-epoch", type=float, default=0.0)
    st.add_argument("--motion-reference", choices=("midpoint", "best"), default="midpoint",
                    help="automatic reference pool for motion compensation")
    st.add_argument("--ring-inner", type=float, default=None, help="Saturn ring inner radius in pixels")
    st.add_argument("--ring-outer", type=float, default=None, help="Saturn ring outer radius in pixels")
    st.add_argument("--ring-transmission", type=float, default=0.35)
    st.add_argument("--sun-lon-deg", type=float, default=None)
    st.add_argument("--sun-lat-deg", type=float, default=None)
    st.add_argument("--moon-x", type=float, default=None)
    st.add_argument("--moon-y", type=float, default=None)
    st.add_argument("--moon-radius", type=float, default=None)
    st.add_argument("--moon-vx", type=float, default=0.0)
    st.add_argument("--moon-vy", type=float, default=0.0)

    cs = sub.add_parser('capture-set', help='write a capture set: several captures of one target stacked as one')
    cs.add_argument('captures', type=Path, nargs='+', help='two or more SER/AVI captures of the same target')
    cs.add_argument('--out', type=Path, default=None,
                    help='set file (default: beside the first capture, named at the set midpoint)')
    pp = sub.add_parser('preprocess', help='independently measure quality/shape/geometry and cache the results')
    pp.add_argument('--path', type=Path, required=True)
    pp.add_argument('--cache', type=Path, help='cache output (default: capture filename plus .planetrecon-preprocess.npz)')
    pp.add_argument('--no-cache-validation', action='store_true',
                    help="capture sets: trust each capture's own preprocessing cache without hashing its pixels")
    pp.add_argument('--config', type=Path, help='optional ReconstructionConfig JSON for calibration and geometry settings')
    pp.add_argument('--device', choices=['auto', 'cpu', 'gpu'], help='measurement backend (default: auto, or configured device)')
    pp.add_argument('--bayer', choices=['mono', 'RGGB', 'BGGR', 'GRBG', 'GBRG'])
    pp.add_argument('--cadence', type=float, help='seconds per frame when timestamps are absent')
    pp.add_argument('--region', help='stack only this detector window: x,y,width,height in pixels (even x,y for colour); its own preprocessing cache')

    ex = sub.add_parser("export", help="export a saved result or full-resolution checkpoint")
    ex.add_argument("--path", type=Path, required=True)
    ex.add_argument("--out", type=Path, required=True)
    ex.add_argument("--encoding", choices=("png16", "tiff16", "tiff32", "tiff32_raw"), default="tiff32")
    for command in (st, ex):
        command.add_argument("--black", type=float, default=None, help="fixed mapped-export black level in result units")
        command.add_argument("--white", type=float, default=None, help="fixed mapped-export white level in result units")
        command.add_argument("--display-gamma", type=float, default=None,
                             help="label as display-rendered and apply power 1/gamma (integer only)")
        command.add_argument("--overwrite", action="store_true", help="allow replacement of an existing exported image")
        command.add_argument("--coverage-tif", action="store_true",
                             help="also write the debug validity/coverage companion TIFF")

    prb = sub.add_parser("probe-device", help="probe CPU/GPU backends and print the selection")
    prb.add_argument("--device", choices=("cpu", "auto", "gpu"), default="auto")

    gui = sub.add_parser("gui", help="Qt6 shell with progressive baseline reconstruction")
    gui.add_argument("--path", type=Path, default=None)
    ser = sub.add_parser("ser", help="Qt6 SER tool: frame quality graph, frame viewer and filtered SER export")
    ser.add_argument("capture", type=Path, nargs="?", default=None)
    ser.add_argument("--path", type=Path, default=None)
    smoke = sub.add_parser("gui-smoke", help="bounded Qt/owned-worker/scientific-save packaging check")
    smoke.add_argument("--out", type=Path, required=True)
    smoke.add_argument("--device", choices=("cpu", "gpu"), default="cpu")

    args = parser.parse_args(argv)
    if args.threads is not None and args.threads < 1:
        parser.error("--threads must be positive")
    applied_threads = apply_thread_limits(args.threads)
    export_config = None
    if args.cmd in ("stack", "export"):
        from planetrecon.export import ExportConfig

        encoding = args.encoding if args.cmd == "export" else args.export
        if encoding:
            try:
                export_config = ExportConfig(encoding, args.black, args.white, args.display_gamma,
                                             args.coverage_tif)
            except ValueError as exc:
                parser.error(str(exc))
        elif (any(v is not None for v in (args.black, args.white, args.display_gamma))
              or args.overwrite or args.coverage_tif):
            parser.error("export mapping, overwrite and coverage options require --export")
        if args.cmd == "stack" and args.checkpoint:
            if args.checkpoint.suffix.lower() != ".npz":
                parser.error("--checkpoint must name an NPZ snapshot")
            if (args.checkpoint.resolve() == args.path.resolve() or
                    (args.checkpoint.exists() and args.checkpoint.samefile(args.path))):
                parser.error("checkpoint cannot replace the input capture")
    if args.cmd == "stack" and (args.resume or args.state_checkpoint):
        if args.state_checkpoint:
            for other in (args.out / "stack.npz", args.checkpoint):
                if other is not None and (args.state_checkpoint.resolve() == other.resolve() or
                        (args.state_checkpoint.exists() and other.exists() and args.state_checkpoint.samefile(other))):
                    parser.error("resumable state and scientific result checkpoints must have different paths")
    if args.cmd == "export":
        from planetrecon.export import export_result
        from planetrecon.result import load_snapshot

        try:
            report = export_result(load_snapshot(args.path), args.out, export_config, overwrite=args.overwrite)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(f"wrote {report.path} metadata={report.sidecar} "
              f"incomplete={report.metadata['result']['incomplete']} counts={report.metadata['counts']}")
        return 0
    if args.cmd == "probe-device":
        from planetrecon.backends import select_backend

        backend, report = select_backend(args.device, threads=applied_threads)
        print(f"requested={report.requested} selected={report.selected} name={report.name}")
        print(f"fallback={report.fallback} reason={report.reason}")
        for warning in report.warnings:
            print(f"warning: {warning}")
        print(f"backend={backend.name} precision={backend.precision}")
        return 0 if not (args.device == "gpu" and report.fallback) else 2
    if args.cmd == 'capture-set':
        from planetrecon.io.capture_set import CaptureSet, default_set_path, write_capture_set
        try:
            path = write_capture_set(args.out or default_set_path(args.captures), args.captures)
            with CaptureSet(path) as captures:  # Validates the members as stacking will.
                print(f'{path} · {len(captures.members)} captures · {captures.n_frames()} frames')
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        return 0
    if args.cmd == 'preprocess':
        from dataclasses import replace
        from planetrecon.io import open_source
        from planetrecon.reconstruction import ReconstructionConfig
        from planetrecon.pipeline.preprocess_cache import preprocess_source, cache_report, default_cache_path
        cfg = (ReconstructionConfig.from_dict(json.loads(args.config.read_text())) if args.config
               else ReconstructionConfig(device='auto', threads=applied_threads))
        updates = {'threads': applied_threads}
        if args.device is not None:
            updates['device'] = args.device
        if args.bayer is not None:
            updates['bayer_override'] = args.bayer
        if args.cadence is not None:
            updates['cadence_s'] = args.cadence
        if args.region is not None:
            from planetrecon.io.region import parse_region
            updates['region'] = parse_region(args.region)
        cfg = replace(cfg, **updates)
        with open_source(args.path, bayer_override=cfg.bayer_override, region=cfg.region,
                         endian_override=cfg.endian_override, endian_convention=cfg.endian_convention,
                         recover_complete_frames=cfg.recover_complete_frames) as source:
            selected = preprocess_source(source, cfg, cache_path=args.cache,
                                         verify_cache=not args.no_cache_validation)
            print(json.dumps(cache_report(selected, args.cache or default_cache_path(source)), indent=2))
        return 0
    if args.cmd == "stack":
        from planetrecon.io import open_source
        from planetrecon.pipeline.baseline import stack_source
        from planetrecon.reconstruction import ReconstructionConfig
        from planetrecon.result import save_snapshot

        args.out.mkdir(parents=True, exist_ok=True)
        export_path = args.out / ("stack.png" if args.export == "png16" else "stack.tif")
        if export_config and export_path.exists() and not args.overwrite:
            parser.error(f"{export_path} exists; use --overwrite to replace it")
        if args.checkpoint:
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        from planetrecon.io.region import parse_region

        def _rad(deg):
            return None if deg is None else float(deg) * math.pi / 180.0

        cfg = ReconstructionConfig(
            device=args.device,
            threads=applied_threads,
            batch_frames=args.batch,
            frame_preselection=not args.no_frame_preselection,
            transparency_compensation=args.transparency_compensation,
            moon_stacking=args.moon_stacking,
            centre_target=args.centre_target,
            drizzle=args.drizzle,
            normalise_brightness=args.normalise_brightness,
            normalise_percent=args.normalise_percent,
            stack_percent=args.stack_percent,
            frame_selection_mode=args.selection_mode,
            local_alignment=(args.local_alignment if args.local_alignment is not None
                             else not args.no_frame_preselection),
            ap_size=args.ap_size,
            fourier_weighting=args.fourier_weighting,
            fourier_power=args.fourier_power,
            max_vram_bytes=None if args.cuda_memory_mib is None else args.cuda_memory_mib * 1024**2,
            max_ram_bytes=None if args.cpu_memory_mib is None else args.cpu_memory_mib * 1024**2,
            region=None if args.region is None else parse_region(args.region),
            bayer_override=args.bayer,
            bias_path=args.bias, dark_path=args.dark, flat_path=args.flat,
            gain_e_per_adu=args.gain, read_noise_e=args.read_noise, saturate_adu=args.saturate,
            geometry_mode=args.geometry,
            field_rate_rad_s=_rad(args.field_rate_deg_s),
            surface_rate_rad_s=_rad(args.surface_rate_deg_s),
            rotation_planet=args.rotation_planet,
            reverse_rotation=args.reverse_rotation,
            limb_darkening_power=args.limb_darkening_power,
            field_angle0_rad=_rad(args.field_angle0_deg) or 0.0,
            flattening=args.flattening,
            equatorial_radius_px=args.radius,
            field_center_x=args.center_x,
            field_center_y=args.center_y,
            pole_pa_rad=_rad(args.pole_pa_deg) or 0.0,
            sub_obs_lat_rad=_rad(args.sub_obs_lat_deg),
            sub_obs_lon0_rad=_rad(args.sub_obs_lon_deg) or 0.0,
            exposure_s=args.exposure,
            cadence_s=args.cadence,
            reference_epoch_s=args.reference_epoch,
            motion_reference=args.motion_reference,
            ring_inner_radius_px=args.ring_inner,
            ring_outer_radius_px=args.ring_outer,
            ring_transmission=args.ring_transmission,
            sun_lon_rad=_rad(args.sun_lon_deg),
            sun_lat_rad=_rad(args.sun_lat_deg),
            moon_x=args.moon_x,
            moon_y=args.moon_y,
            moon_radius_px=args.moon_radius,
            moon_vx_px_s=args.moon_vx,
            moon_vy_px_s=args.moon_vy,
        )
        with open_source(
            args.path,
            region=cfg.region,
            bayer_override=args.bayer,
        ) as source:
            result = stack_source(source, cfg, on_event=(
                (lambda snapshot, info: save_snapshot(args.checkpoint, snapshot)
                 if snapshot.stage not in ('setup', 'cache_ready') else None) if args.checkpoint else None),
                resume_from=args.resume, state_checkpoint=args.state_checkpoint,
                preprocessing_cache=args.preprocessing_cache, verify_cache=not args.no_cache_validation)
        npz = args.out / "stack.npz"
        save_snapshot(npz, result)
        if export_config:
            from planetrecon.export import export_result

            try:
                report = export_result(result, export_path, export_config, overwrite=args.overwrite)
            except (OSError, ValueError) as exc:
                parser.error(f"export failed: {exc}; full result retained at {npz}")
            print(f"wrote {report.path} metadata={report.sidecar} counts={report.metadata['counts']}")
        quality = result.provenance.get("stack_quality")
        if quality:
            from planetrecon.pipeline.stack_quality import describe
            print("stack quality: " + quality.get("unavailable", "") if "unavailable" in quality
                  else "stack quality: " + describe(quality))
        print(
            f"wrote {npz} backend={result.backend} n_used={result.n_used} "
            f"rejected={result.n_rejected} incomplete={result.incomplete}"
        )
        for warning in result.warnings:
            print(f"warning: {warning}")
        return 0
    if args.cmd == "gui":
        from planetrecon.gui.app import main as gui_main

        argv = [] if args.path is None else [str(args.path)]
        return gui_main(argv)
    if args.cmd == "ser":
        from planetrecon.gui.ser_app import main as ser_main

        if args.capture is not None and args.path is not None:
            parser.error("give the capture once, either positionally or with --path")
        capture = args.capture if args.capture is not None else args.path
        return ser_main([] if capture is None else [str(capture)])
    if args.cmd == "gui-smoke":
        from planetrecon.gui.smoke import run_smoke

        return run_smoke(args.out, args.device)
    parser.error("unknown command")
    return 2
