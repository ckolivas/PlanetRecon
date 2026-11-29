"""Owned reconstruction jobs: process lifecycle, cancel, checkpoints, events."""

from __future__ import annotations

import json
import multiprocessing
import os
import queue
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TYPE_CHECKING

from planetrecon import constants as C
from planetrecon.reconstruction import ReconstructionConfig
from planetrecon.runtime import apply_thread_limits

if TYPE_CHECKING:
    from planetrecon.result import ReconstructionResult


JobState = str  # queued, running, completed, failed, cancelled


@dataclass
class JobEvent:
    job_id: str
    seq: int
    kind: str
    payload: dict[str, Any] = field(default_factory=dict)


def _put_event(q, event: JobEvent, cancel_event=None) -> bool:
    # Optional UI updates must never stall processing or cancellation. The
    # terminal event carries the final image even when previews were dropped.
    if event.kind in ("preview", "progress", "snapshot", "source", "geometry_estimate", "preprocessing_cache"):
        try:
            q.put_nowait(event)
        except queue.Full:
            return False
        return True
    while cancel_event is None or not cancel_event.is_set():
        try:
            q.put(event, timeout=0.1)
            return True
        except queue.Full:
            continue
    return False


def result_payload(result):
    return {**result.metadata(), "image": result.image, "coverage": result.coverage,
            "validity": result.validity, "layer_coverage": result.layer_coverage}


def result_from_payload(payload):
    from planetrecon.result import ReconstructionResult

    return ReconstructionResult(**{k: v for k, v in payload.items()
                                   if k in ReconstructionResult.__dataclass_fields__})


def input_frame_preview(source, index=0, limit=512):
    """Read only the requested observation and return a bounded colour preview."""
    import numpy as np
    from planetrecon.detector import is_bayer, nearest_debayer_preview

    if not 0 <= index < source.n_frames():
        raise ValueError('preview frame is outside the capture')
    raw = source.read_raw(index)
    color = source.color_mode()
    if color == 'BGR':
        raw = raw[..., ::-1]
    step = max(1, int(np.ceil(max(raw.shape[:2]) / limit)))
    bayer = is_bayer(color)
    preview = nearest_debayer_preview(raw, color, stride=step) if bayer else np.array(raw[::step, ::step], copy=True)
    return {'input_image': preview, 'input_frame_index': index,
            'input_max': float(np.max(raw, where=np.isfinite(raw), initial=0)),
            'input_stride': step, 'input_view': 'nearest-neighbour Bayer RGB' if bayer else color}


def _watch_parent() -> None:
    """Stop owned work after a hard parent crash, on spawn-supported platforms."""
    import threading
    parent = multiprocessing.parent_process()
    if parent is None:
        return
    def watch():
        while True:
            if not parent.is_alive():
                # No live UI can receive events. Do not wait for queue feeders.
                os._exit(1)
            time.sleep(0.25)
    threading.Thread(target=watch, name="planetrecon-parent-watch", daemon=True).start()


def _worker_main(job_id, source_path, config_dict, event_q, cancel_event, *args):
    _watch_parent()
    from planetrecon.memory import cpu_memory_limit
    try:
        with cpu_memory_limit(config_dict.get('max_ram_bytes')):
            _worker_run(job_id, source_path, config_dict, event_q, cancel_event, *args)
    except Exception as exc:
        # A memory failure may prevent the normal handler from allocating an
        # event. The process ceiling has now been restored for terminal reporting.
        _put_event(event_q, JobEvent(job_id, 2**63-1, 'error', {
            'message': str(exc) or 'CPU process memory limit exceeded'}), cancel_event)


def _worker_run(
    job_id: str,
    source_path: str,
    config_dict: dict,
    event_q,
    cancel_event,
    checkpoint_dir: str | None,
    snapshot_request=None,
    inspect_only: bool = False,
    resume_from: str | None = None,
    state_checkpoint: str | None = None,
    preprocess_only: bool = False,
    auto_output_epoch: bool = False,
    emit_previews: bool = True,
    preview_frame: int | None = None,
    cache_validation=None,
    measure_geometry: bool = True,
    verify_cache: bool = True,
) -> None:
    apply_thread_limits(config_dict.get("threads"))
    # Spawn imports this module before entering the worker. Keep numerical
    # imports here so the requested thread limit precedes BLAS initialisation.
    from planetrecon.io.source import open_source
    from planetrecon.pipeline.baseline import stack_source

    from planetrecon.pipeline.preprocess_cache import CacheValidation
    cache_validation = CacheValidation(**(cache_validation or {}))
    seq = 0
    source = None

    def emit(kind: str, payload: dict) -> bool:
        nonlocal seq
        seq += 1
        return _put_event(event_q, JobEvent(job_id, seq, kind, payload), None if kind == 'cancelled' else cancel_event)

    try:
        config = ReconstructionConfig.from_dict(config_dict)
        source = open_source(
            source_path,
            endian_convention=config.endian_convention,
            endian_override=config.endian_override,
            bayer_override=config.bayer_override,
            recover_complete_frames=config.recover_complete_frames,
            crop=config.crop,
            region=config.region,
        )

        def whole_frame_preview(index=0):
            """The input preview shows the whole detector, where a stacking region is chosen."""
            if config.region is None:
                return input_frame_preview(source, index)
            with open_source(source_path, endian_convention=config.endian_convention,
                             endian_override=config.endian_override, bayer_override=config.bayer_override,
                             recover_complete_frames=config.recover_complete_frames, crop=config.crop) as whole:
                return input_frame_preview(whole, index)
        if preview_frame is not None:
            emit('completed', whole_frame_preview(preview_frame))
            return
        if auto_output_epoch and (inspect_only or preprocess_only):
            from dataclasses import replace
            from planetrecon.geometry.pose import capture_timing
            timing = capture_timing(source, cadence_s=config.cadence_s)
            if timing['status'] == 'available':
                config = replace(config, reference_epoch_s=timing['duration_s'] / 2.)
        emit("progress", {"stage": "scan", "fraction": 0.0})
        if (snapshot_request is not None or inspect_only or preprocess_only) and not cancel_event.is_set():
            from planetrecon.geometry.pose import capture_timing

            payload = {**whole_frame_preview(), 'source_metadata': source.metadata().as_dict(),
                       'capture_timing': capture_timing(source, cadence_s=config.cadence_s)}
            if inspect_only:
                from planetrecon.pipeline.preprocess_cache import (load_cache, calibration_for, quality_plot_data,
                                                                   effective_selection)
                selected, payload['preprocessing_cache'] = effective_selection(*load_cache(
                    source, config, calibration_for(source, config),
                    validation=cache_validation, verify=verify_cache,
                    should_cancel=cancel_event.is_set,
                    on_progress=lambda done, total: emit('progress', {
                        'stage': f'Validating cached preprocessing: {done:,}/{total:,} frames',
                        'fraction': done / max(total, 1), 'backend': 'cpu'})), config)
                if selected is not None:
                    payload['preprocessing_cache']['frame_quality'] = quality_plot_data(selected)
                payload['cache_validation'] = vars(cache_validation).copy()
            emit("completed" if inspect_only else "source", payload)
            if inspect_only:
                return
        if preprocess_only:
            from planetrecon.pipeline.preprocess_cache import (preprocess_source, cache_report, default_cache_path,
                                                               quality_plot_data, effective_selection)
            emit('progress', {'stage': 'Preprocessing: starting', 'fraction': None, 'backend': 'cpu'})
            preprocessing_device = {'backend': 'cpu'}
            def preprocessing_backend(report):
                preprocessing_device.update(report)
                emit('progress', {'stage': 'Preprocessing: ' + report.get('phase', 'quality and shape'),
                    'fraction': None, 'backend': report['backend'], 'device_report': report})
            selected = preprocess_source(source, config, should_cancel=cancel_event.is_set,
                validation=cache_validation, on_device=preprocessing_backend,
                measure_geometry=measure_geometry, verify_cache=verify_cache,
                on_progress=lambda done, total: emit('progress', {'stage': 'Preprocessing: ' + preprocessing_device.get('phase', 'quality and shape'),
                    'fraction': done/max(total, 1), 'backend': preprocessing_device['backend'],
                    'device_report': dict(preprocessing_device)}))
            selected, report = effective_selection(selected, cache_report(selected, default_cache_path(source)), config)
            report['frame_quality'] = quality_plot_data(selected)
            # The final event owns the preview too: optional source events may
            # have been dropped. No second worker or full cache re-read is needed.
            emit('completed', {**payload, 'preprocessing_cache': report,
                               'preprocessing_completed': True,
                               'cache_validation': vars(cache_validation).copy()})
            return
        if config.geometry_mode != "none":
            emit("progress", {"stage": "pose estimation", "fraction": None, "backend": "cpu",
                              "device_report": {"reason": "Pose estimation uses CPU; stacking uses the selected supported backend"}})

        def on_event(result: ReconstructionResult, info: dict) -> None:
            if result.stage == 'setup':
                emit('progress', {'stage': info['phase'], 'n_used': 0, 'backend': info.get('backend'),
                                  'fraction': info['n_processed'] / max(info['n_total'], 1)})
                return
            if result.stage == 'cache_ready':
                emit('preprocessing_cache', result.provenance.get('preprocessing_cache', {}))
                return
            if result.stage == 'preprocessing':
                if 'geometry_estimate' in info:
                    emit('geometry_estimate', info['geometry_estimate'])
                emit('progress', {'stage': 'preprocessing: ' + info.get('phase', 'quality and planet size'),
                    'fraction': info.get('n_processed', 0) / max(info.get('n_total', 1), 1),
                    'n_used': 0, 'backend': 'cpu'})
                return
            if snapshot_request is not None and snapshot_request.is_set() and result.n_used:
                snapshot_request.clear()
                if not emit("snapshot", result_payload(result)):
                    snapshot_request.set()
            if emit_previews:
                preview = result.copy_preview()
                emit(
                    "preview",
                    {
                        "stage": result.stage,
                        "n_used": result.n_used,
                        "n_rejected": result.n_rejected,
                        "backend": result.backend,
                        "incomplete": result.incomplete,
                        "image": preview.image,
                        "coverage": preview.coverage,
                        "validity": preview.validity,
                        "spatial_stride": preview.spatial_stride,
                        "layer_coverage": preview.layer_coverage,
                        "channel_order": result.channel_order,
                        "reference_epoch": result.reference_epoch,
                        "warnings": result.warnings,
                        "fraction": float(info.get("n_processed", 0))
                        / max(float(info.get("n_total", 1)), 1.0),
                    },
                )
            emit(
                "progress",
                {
                    "stage": result.stage,
                    "fraction": float(info.get("n_processed", 0))
                    / max(float(info.get("n_total", 1)), 1.0),
                    "n_used": result.n_used,
                    "backend": result.backend,
                    # Translation stacks report the device in ``info`` so progress need not form the result.
                    "device_report": (info["device_report"] if "device_report" in info
                                      else result.provenance.get("device_report", {})),
                    "warnings": result.warnings,
                },
            )
            if checkpoint_dir:
                _write_checkpoint(checkpoint_dir, job_id, config, result)

        result = stack_source(
            source,
            config,
            on_event=on_event,
            should_cancel=cancel_event.is_set,
            resume_from=resume_from,
            state_checkpoint=state_checkpoint,
            cache_validation=cache_validation,
            verify_cache=verify_cache,
        )
        source.close()
        source = None
        if cancel_event.is_set():
            emit("cancelled", {"n_used": result.n_used})
            return
        emit("completed", {**result_payload(result), 'cache_validation': vars(cache_validation).copy()})

    except InterruptedError:
        emit('cancelled', {'n_used': 0})
    except Exception as exc:
        emit(
            "error",
            {"message": str(exc), "traceback": traceback.format_exc()},
        )
    finally:
        if source is not None:
            source.close()
        if cancel_event.is_set():
            # A caller cancelling a job does not need its queued previews.
            event_q.cancel_join_thread()


def _write_checkpoint(
    directory: str,
    job_id: str,
    config: ReconstructionConfig,
    result: ReconstructionResult,
) -> None:
    import numpy as np

    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    dest = path / f"{job_id}.npz"
    meta = {
        "job_id": job_id,
        "config": config.to_dict(),
        "operator": config.baseline_operator_version,
        "schema": C.JOB_SCHEMA,
        "schema_version": C.JOB_SCHEMA_VERSION,
        "n_used": result.n_used,
        "n_rejected": result.n_rejected,
        "units": result.units,
        "channel_order": result.channel_order,
        "reference_epoch": result.reference_epoch,
        "incomplete": result.incomplete,
        "provenance": result.provenance,
        "layer_names": sorted(result.layer_coverage),
        "result": result.metadata(),
    }
    tmp = dest.with_suffix(".tmp.npz")
    try:
        np.savez_compressed(tmp, image=result.image, coverage=result.coverage,
                            validity=result.validity, metadata=json.dumps(meta, sort_keys=True),
                            **{f"layer_coverage__{name}": value for name, value in result.layer_coverage.items()})
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def load_checkpoint(path: Path, config: ReconstructionConfig) -> dict:
    import numpy as np

    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        if "metadata" not in data:
            raise ValueError("legacy non-atomic checkpoint is unsupported")
        meta = json.loads(str(data["metadata"]))
        arrays = {key: data[key] for key in ("image", "coverage", "validity")}
        arrays["layer_coverage"] = {name: data[f"layer_coverage__{name}"]
                                    for name in meta.get("layer_names", [])}
    if meta.get("schema") != C.JOB_SCHEMA or meta.get("schema_version") != C.JOB_SCHEMA_VERSION:
        raise ValueError("unsupported checkpoint schema")
    stored = ReconstructionConfig.from_dict(meta["config"])
    if stored.to_json() != config.to_json():
        raise ValueError("checkpoint config does not match the running job")
    if meta.get("operator") != config.baseline_operator_version:
        raise ValueError("checkpoint operator version is incompatible")
    return {**arrays, "meta": meta}


@dataclass
class JobHandle:
    job_id: str
    process: multiprocessing.Process
    events: multiprocessing.Queue
    cancel_event: multiprocessing.Event
    state: JobState = "queued"
    started: float = field(default_factory=time.time)
    last_seq: int = 0
    snapshot_request: Any = None

    def poll(self, timeout: float = 0.0) -> list[JobEvent]:
        out = []
        # Cancellation may abandon the queue feeder halfway through a large
        # snapshot. Never enter recv() on that pipe once cancellation is set.
        if self.cancel_event.is_set():
            if not self.process.is_alive() and self.state not in ("completed", "failed", "cancelled"):
                self.state = "cancelled"
                self.last_seq += 1
                return [JobEvent(self.job_id, self.last_seq, "cancelled")]
            return out
        deadline = time.time() + timeout
        def accept(event):
            if event.job_id != self.job_id or event.seq <= self.last_seq:
                return
            self.last_seq = max(self.last_seq, event.seq)
            out.append(event)
            terminal = {"completed": "completed", "cancelled": "cancelled",
                        "failed": "failed", "error": "failed"}
            if event.kind in terminal:
                self.state = terminal[event.kind]

        while True:
            remaining = deadline - time.time()
            if remaining < 0 and timeout > 0:
                break
            try:
                event = self.events.get(timeout=max(remaining, 0.0) if timeout else 0.0)
            except queue.Empty:
                break
            accept(event)
        if self.state == "queued" and self.process.is_alive():
            self.state = "running"
        if self.state in ("queued", "running") and not self.process.is_alive():
            # Recheck after observing exit: the child may have flushed its last
            # event between the earlier queue read and is_alive().
            while True:
                try:
                    accept(self.events.get_nowait())
                except queue.Empty:
                    break
            if self.state in ("queued", "running") and self.process.exitcode is not None:
                if self.cancel_event.is_set():
                    accept(JobEvent(self.job_id, self.last_seq + 1, "cancelled"))
                else:
                    accept(JobEvent(self.job_id, self.last_seq + 1, "error", {
                        "message": f"worker exited without a result (code {self.process.exitcode})"
                    }))
        return out

    def cancel(self, grace_s: float = 2.0) -> None:
        self.cancel_event.set()
        deadline = time.monotonic() + grace_s
        while self.process.is_alive() and time.monotonic() < deadline:
            self.poll()
            self.process.join(timeout=0.02)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=1.0)
        if self.process.is_alive():
            self.process.kill()
            self.process.join(timeout=1.0)
        self.state = "cancelled"

    def close(self) -> None:
        if self.state in ("completed", "failed"):
            self.process.join(timeout=1.0)
        if self.process.is_alive():
            self.cancel()
        else:
            self.process.join()
        try:
            self.events.close()
        except Exception:
            pass


def start_stack_job(
    source_path: str | Path,
    config: ReconstructionConfig,
    *,
    job_id: str | None = None,
    checkpoint_dir: str | Path | None = None,
    queue_size: int = 8,
    inspect_only: bool = False,
    resume_from: str | Path | None = None,
    state_checkpoint: str | Path | None = None,
    preprocess_only: bool = False,
    auto_output_epoch: bool = False,
    emit_previews: bool = True,
    preview_frame: int | None = None,
    cache_validation=None,
    measure_geometry: bool = True,
    verify_cache: bool = True,
) -> JobHandle:
    """``verify_cache=False`` trusts a preprocessing cache whose header, frame count,
    timestamps and calibration match, without hashing the capture's pixels when the
    file-metadata proof does not hold. Opening a capture always inspects this way; a
    stack (or a capture set's preprocessing, reusing its captures' caches) does so only
    when cache validation is turned off, and records the cache unverified."""
    ctx = multiprocessing.get_context("spawn")
    job_id = job_id or f"job-{os.getpid()}-{int(time.time() * 1000)}"
    if preview_frame is not None:
        if type(preview_frame) is not int or preview_frame < 0:
            raise ValueError('preview frame must be a nonnegative integer')
        if inspect_only or preprocess_only or auto_output_epoch or any(
                value is not None for value in (resume_from, state_checkpoint, checkpoint_dir)):
            raise ValueError('frame preview cannot be combined with processing or checkpoint options')
    if inspect_only and preprocess_only:
        raise ValueError('choose inspection or preprocessing')
    if not measure_geometry and not preprocess_only:
        raise ValueError('geometry can only be skipped when preprocessing')
    if auto_output_epoch and not (inspect_only or preprocess_only):
        raise ValueError('automatic output epoch is only resolved during inspection/preprocessing')
    if (inspect_only or preprocess_only) and (resume_from is not None or state_checkpoint is not None):
        raise ValueError('input inspection and preprocessing cannot use accumulator checkpoints')
    if state_checkpoint is not None and checkpoint_dir is not None:
        state, snapshot = Path(state_checkpoint), Path(checkpoint_dir) / f'{job_id}.npz'
        if state.resolve() == snapshot.resolve() or (state.exists() and snapshot.exists() and state.samefile(snapshot)):
            raise ValueError('resumable state and result checkpoint must have different paths')
    from planetrecon.event_transport import FileEventQueue

    event_q = FileEventQueue.create(ctx, maxsize=max(2, int(queue_size)))
    cancel_event = ctx.Event()
    snapshot_request = ctx.Event()
    proc = ctx.Process(
        target=_worker_main,
        args=(
            job_id,
            str(source_path),
            config.to_dict(),
            event_q,
            cancel_event,
            None if checkpoint_dir is None else str(checkpoint_dir),
            snapshot_request,
            inspect_only,
            None if resume_from is None else str(resume_from),
            None if state_checkpoint is None else str(state_checkpoint),
            preprocess_only,
            auto_output_epoch,
            emit_previews,
            preview_frame,
            cache_validation,
            measure_geometry,
            verify_cache,
        ),
        name=f"planetrecon-job-{job_id}",
        daemon=True,
    )
    handle = JobHandle(job_id, proc, event_q, cancel_event, state="queued", snapshot_request=snapshot_request)
    try:
        proc.start()
    except BaseException:
        event_q.close()
        raise
    handle.state = "running"
    return handle
