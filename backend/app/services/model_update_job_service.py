from __future__ import annotations

from datetime import datetime
from pathlib import Path
from threading import Lock, Thread
from typing import Any
import os
import shutil
import uuid
import time
import json
import csv

from backend.app.config import settings
from backend.app.database import SessionLocal
from backend.app.models import AdminUser, Item, TrainingRun, DatasetGenerationRun


MODEL_UPDATE_STEPS = [
    {'index': 1, 'name': 'Generating Data', 'implemented': True},
    {'index': 2, 'name': 'Model Training and Validation', 'implemented': True},
    {'index': 3, 'name': 'Producing Metrics', 'implemented': True},
    {'index': 4, 'name': 'Saving Model', 'implemented': True},
]

JOBS: dict[str, dict[str, Any]] = {}
JOBS_LOCK = Lock()


def _now_iso() -> str:
    return datetime.now().isoformat(timespec='seconds')


def _seconds_since_iso(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, (datetime.now() - datetime.fromisoformat(value)).total_seconds())
    except Exception:
        return None


def _elapsed_payload(job: dict[str, Any]) -> dict[str, Any]:
    started = job.get('started_at') or job.get('created_at')
    elapsed = _seconds_since_iso(started)
    return {
        'started_at': started,
        'elapsed_seconds': round(elapsed, 1) if elapsed is not None else None,
        'elapsed_human': _format_elapsed(elapsed) if elapsed is not None else '0s',
    }


def _format_elapsed(seconds: float | None) -> str:
    if seconds is None:
        return '0s'
    total = int(max(0, seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f'{hours}h {minutes}m {secs}s'
    if minutes:
        return f'{minutes}m {secs}s'
    return f'{secs}s'


def _heartbeat_payload(job: dict[str, Any]) -> dict[str, Any]:
    last = job.get('last_heartbeat_at') or job.get('updated_at')
    age = _seconds_since_iso(last)
    warning = int(settings.job_heartbeat_warning_seconds)
    timeout = int(settings.job_heartbeat_timeout_seconds)
    if age is None:
        state = 'unknown'
    elif age >= timeout:
        state = 'timed_out'
    elif age >= warning:
        state = 'warning'
    else:
        state = 'ok'
    return {
        'last_heartbeat_at': last,
        'heartbeat_age_seconds': round(age, 1) if age is not None else None,
        'heartbeat_state': state,
        'heartbeat_warning_seconds': warning,
        'heartbeat_timeout_seconds': timeout,
        'heartbeat_interval_seconds': int(settings.job_heartbeat_interval_seconds),
    }


def _enrich_or_mark_stalled(job_id: str, mutate: bool = True) -> dict[str, Any] | None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return None
        heartbeat = _heartbeat_payload(job)
        if (
            mutate
            and job.get('status') in {'queued', 'running'}
            and heartbeat.get('heartbeat_state') == 'timed_out'
        ):
            job['status'] = 'stalled'
            job['error'] = 'No backend heartbeat was received within the timeout window. The backend runtime may have disconnected, timed out, or the job may have stalled.'
            job['current_action'] = job['error']
            job['updated_at'] = _now_iso()
            logs = job.setdefault('logs', [])
            if not logs or logs[-1] != job['current_action']:
                logs.append(job['current_action'])
                del logs[:-60]
        enriched = dict(job)
        enriched.update(_heartbeat_payload(job))
        enriched.update(_elapsed_payload(job))
        return enriched


def _format_bytes(num_bytes: int | float) -> str:
    value = float(num_bytes)
    units = ['B', 'KB', 'MB', 'GB', 'TB']
    for unit in units:
        if abs(value) < 1024 or unit == units[-1]:
            return f'{value:.1f} {unit}' if unit != 'B' else f'{int(value)} B'
        value /= 1024
    return f'{value:.1f} TB'


def _path_disk_usage(path: Path) -> dict[str, Any]:
    path.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(path)
    return {
        'total_bytes': usage.total,
        'used_bytes': usage.used,
        'free_bytes': usage.free,
        'total_human': _format_bytes(usage.total),
        'used_human': _format_bytes(usage.used),
        'free_human': _format_bytes(usage.free),
    }


def _detect_device() -> dict[str, Any]:
    try:
        import torch  # type: ignore
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return {
                'device_type': 'CUDA',
                'device_name': torch.cuda.get_device_name(0),
                'status_color': 'green',
                'status_label': 'GPU available',
                'memory_total_bytes': props.total_memory,
                'memory_total_human': _format_bytes(props.total_memory),
            }
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return {
                'device_type': 'MPS',
                'device_name': 'Apple Metal Performance Shaders',
                'status_color': 'yellow',
                'status_label': 'MPS available',
                'memory_total_bytes': None,
                'memory_total_human': 'Shared system memory',
            }
    except Exception:
        pass
    return {
        'device_type': 'CPU',
        'device_name': 'CPU runtime',
        'status_color': 'red',
        'status_label': 'CPU only',
        'memory_total_bytes': None,
        'memory_total_human': 'System RAM',
    }


def _current_memory() -> dict[str, Any]:
    try:
        import psutil  # type: ignore
        vm = psutil.virtual_memory()
        payload = {
            'total_bytes': vm.total,
            'used_bytes': vm.used,
            'available_bytes': vm.available,
            'percent': vm.percent,
            'total_human': _format_bytes(vm.total),
            'used_human': _format_bytes(vm.used),
            'available_human': _format_bytes(vm.available),
        }
    except Exception as exc:
        payload = {'error': str(exc)}
    try:
        import torch  # type: ignore
        if torch.cuda.is_available():
            total = torch.cuda.get_device_properties(0).total_memory
            allocated = torch.cuda.memory_allocated(0)
            reserved = torch.cuda.memory_reserved(0)
            payload['gpu_total_human'] = _format_bytes(total)
            payload['gpu_allocated_human'] = _format_bytes(allocated)
            payload['gpu_reserved_human'] = _format_bytes(reserved)
            payload['gpu_percent_reserved'] = round((reserved / total) * 100, 1) if total else None
    except Exception:
        pass
    return payload


def _environment_label() -> str:
    if os.path.exists('/content') or 'COLAB_GPU' in os.environ or 'google.colab' in os.environ.get('PYTHONPATH', ''):
        return 'Hosted runtime'
    return 'Local'


def get_runtime_info() -> dict[str, Any]:
    runtime_root = Path(settings.synthetic_runtime_root)
    project_root = settings.project_root
    return {
        'workflow_release': 'v0',
        'environment': _environment_label(),
        'device': _detect_device(),
        'memory': _current_memory(),
        'runtime_disk': _path_disk_usage(runtime_root),
        'project_disk': _path_disk_usage(project_root),
        'runtime_root': str(runtime_root),
        'project_root': str(project_root),
    }


def _largest_background_bytes(background_root: Path) -> int:
    valid_suffixes = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
    if not background_root.exists():
        return 0
    sizes = [p.stat().st_size for p in background_root.rglob('*') if p.is_file() and p.suffix.lower() in valid_suffixes]
    return max(sizes) if sizes else 0


def get_update_estimate(db) -> dict[str, Any]:
    active_item_count = db.query(Item).filter(Item.deleted_at.is_(None)).count()
    expected_images = active_item_count * int(settings.synthetic_images_per_item)
    image_size = int(settings.synthetic_image_size)
    background_root = settings.project_root / settings.background_dir
    largest_bg = _largest_background_bytes(background_root)
    rough_jpeg_bytes = max(largest_bg, int(image_size * image_size * 3 * 0.22))
    estimated_required_bytes = int(expected_images * rough_jpeg_bytes * 1.5)

    runtime_root = Path(settings.synthetic_runtime_root)
    documentation_root = settings.project_root / settings.synthetic_temp_dir
    runtime_info = get_runtime_info()
    return {
        'workflow_release': 'v0',
        'active_item_count': active_item_count,
        'images_per_item': int(settings.synthetic_images_per_item),
        'expected_images': expected_images,
        'image_size': image_size,
        'largest_background_bytes': largest_bg,
        'largest_background_human': _format_bytes(largest_bg),
        'estimated_required_bytes': estimated_required_bytes,
        'estimated_required_human': _format_bytes(estimated_required_bytes),
        'runtime_root': str(runtime_root),
        'documentation_root': str(documentation_root),
        'runtime_disk': _path_disk_usage(runtime_root),
        'documentation_disk': _path_disk_usage(documentation_root),
        'memory': runtime_info['memory'],
        'device': runtime_info['device'],
        'environment': runtime_info['environment'],
        'training_config': {
            'model': settings.yolo_model_name,
            'epochs_cap': int(settings.yolo_epochs),
            'early_stopping_patience': int(settings.yolo_patience),
            'requested_batch_size': int(settings.yolo_batch_size),
            'batch_cap': int(settings.yolo_batch_cap),
            'cpu_batch_size': int(settings.yolo_cpu_batch_size),
            'cpu_training_note': 'CPU fallback uses batch=1 for stability; GPU/CUDA is always prioritized.',
            'batch_fallback': 'power_of_two_halving',
            'save_period_epochs': int(settings.yolo_save_period),
            'image_size': int(settings.yolo_imgsz),
            'confidence_threshold': float(settings.yolo_conf_threshold),
            'iou_threshold': float(settings.yolo_iou_threshold),
            'hyperparameter_tuning': False,
            'yolo_project_dir': str(settings.yolo_project_dir),
        },
        'synthetic_generation': {
            'parallel_mode': settings.synthetic_parallel_mode,
            'parallel_workers_setting': int(settings.synthetic_parallel_workers),
            'note': 'When CUDA is available and mode is auto, synthetic scene creation uses parallel CPU workers while the GPU remains reserved for YOLO training.'
        },
        'dataset_cache_dir': str(settings.project_root / settings.synthetic_dataset_cache_dir),
        'background_cache_dir': str(settings.project_root / settings.background_cache_dir),
        'checkpoint_save_period_epochs': int(settings.yolo_save_period),
        'full_dataset_copied_to_project_workspace': bool(settings.synthetic_copy_full_dataset_to_workspace),
        'note': 'Estimate is approximate. Heavy synthetic images/labels run on runtime disk. YOLO workspace/checkpoints are written to the project workspace so last.pt can persist across browser/proxy disconnects. If the backend runtime is stopped, the active process cannot continue, but the database records, item refs, models, training runs, and saved YOLO checkpoints remain available.',
    }


def create_job(actor_user_id: int | None, requested_batch_size: int | None = None) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:12]
    job = {
        'job_id': job_id,
        'status': 'queued',
        'created_at': _now_iso(),
        'started_at': None,
        'updated_at': _now_iso(),
        'last_heartbeat_at': _now_iso(),
        'heartbeat_count': 0,
        'step_index': 1,
        'step_name': 'Generating Data',
        'overall_percent': 0,
        'current_step_percent': 0,
        'current_action': 'Queued model update job.',
        'heartbeat_warning_seconds': int(settings.job_heartbeat_warning_seconds),
        'heartbeat_timeout_seconds': int(settings.job_heartbeat_timeout_seconds),
        'steps': MODEL_UPDATE_STEPS,
        'logs': ['Queued model update job.'],
        'summary': None,
        'error': None,
        'actor_user_id': actor_user_id,
        'requested_batch_size': int(requested_batch_size) if requested_batch_size else int(settings.yolo_batch_size),
        'runtime': get_runtime_info(),
    }
    with JOBS_LOCK:
        JOBS[job_id] = job
    return job


def get_job(job_id: str) -> dict[str, Any] | None:
    return _enrich_or_mark_stalled(job_id, mutate=True)


def get_active_job() -> dict[str, Any] | None:
    with JOBS_LOCK:
        job_ids = [str(job.get('job_id')) for job in reversed(list(JOBS.values()))]
    for job_id in job_ids:
        job = _enrich_or_mark_stalled(job_id, mutate=True)
        if job and job.get('status') in {'queued', 'running'}:
            return job
    return None




def _latest_checkpoint_for_training_run(training_run_id: int) -> dict[str, Any] | None:
    """Find the best persisted YOLO checkpoint for an interrupted run.

    The resume workflow prefers YOLO's normal last.pt because extra every-N-epoch
    checkpoint files are disabled by default to reduce storage. Older epoch*.pt
    files are used only if last.pt is unavailable.
    """
    import re

    workspace = Path(settings.yolo_project_dir)
    run_dirs = [p for p in workspace.glob(f'run_{training_run_id}_*') if p.is_dir()]
    if not run_dirs:
        return None

    epoch_candidates: list[tuple[int, float, Path]] = []
    last_candidates: list[Path] = []
    for run_dir in run_dirs:
        weights = run_dir / 'weights'
        for p in weights.glob('epoch*.pt'):
            match = re.search(r'epoch(\d+)\.pt$', p.name)
            if match and p.exists() and p.is_file():
                epoch_candidates.append((int(match.group(1)), p.stat().st_mtime, p))
        last = weights / 'last.pt'
        if last.exists() and last.is_file():
            last_candidates.append(last)

    selected: Path | None = None
    selected_epoch: int | None = None
    selected_source = None
    if last_candidates:
        selected = max(last_candidates, key=lambda p: p.stat().st_mtime)
        selected_source = 'last_checkpoint'
    elif epoch_candidates:
        selected_epoch, _, selected = max(epoch_candidates, key=lambda row: (row[0], row[1]))
        selected_source = 'legacy_epoch_checkpoint'

    if selected is None:
        return None

    run_dir = selected.parent.parent
    last_epoch = selected_epoch
    results_csv = run_dir / 'results.csv'
    if results_csv.exists():
        try:
            with results_csv.open('r', encoding='utf-8') as f:
                last_epoch = max(0, sum(1 for _ in f) - 1)
        except Exception:
            last_epoch = None

    return {
        'checkpoint_path': str(selected),
        'yolo_run_dir': str(run_dir),
        'last_epoch': last_epoch,
        'checkpoint_name': selected.name,
        'checkpoint_source': selected_source,
        'save_period_epochs': int(settings.yolo_save_period),
        'resume_note': 'Resume uses the latest YOLO last.pt/best.pt checkpoint when available.',
    }


def _dataset_cache_for_training_run(db, training_run: TrainingRun) -> dict[str, Any] | None:
    cache_dir = settings.project_root / settings.synthetic_dataset_cache_dir / f'run_{int(training_run.training_run_id):06d}'
    data_yaml = cache_dir / 'data.yaml'
    base_payload = {'dataset_cache_dir': str(cache_dir), 'training_data_yaml': str(data_yaml)}

    # Add original runtime paths if known. This lets the resume workflow restore the
    # the workspace cache back to the same fast /content path used when the checkpoint was
    # first created, so YOLO resume can find the dataset without training on the workspace.
    try:
        generation = db.query(DatasetGenerationRun).filter(DatasetGenerationRun.training_run_id == training_run.training_run_id).order_by(DatasetGenerationRun.generation_run_id.desc()).first()
        if generation and generation.summary_json:
            payload = json.loads(generation.summary_json)
            if payload.get('runtime_run_dir'):
                base_payload['original_runtime_run_dir'] = payload.get('runtime_run_dir')
            if payload.get('runtime_latest_dir'):
                base_payload['original_runtime_latest_dir'] = payload.get('runtime_latest_dir')
    except Exception:
        pass

    if data_yaml.exists():
        return base_payload

    # Fall back to summary JSON saved in the TrainingRun / DatasetGenerationRun.
    try:
        if training_run.metrics_json:
            payload = json.loads(training_run.metrics_json)
            data_yaml_value = payload.get('training_data_yaml')
            cache_value = payload.get('dataset_cache_dir')
            if payload.get('runtime_run_dir'):
                base_payload['original_runtime_run_dir'] = payload.get('runtime_run_dir')
            if data_yaml_value and Path(data_yaml_value).exists():
                return {**base_payload, 'dataset_cache_dir': cache_value or str(Path(data_yaml_value).parent), 'training_data_yaml': data_yaml_value}
    except Exception:
        pass
    try:
        generation = db.query(DatasetGenerationRun).filter(DatasetGenerationRun.training_run_id == training_run.training_run_id).order_by(DatasetGenerationRun.generation_run_id.desc()).first()
        if generation and generation.summary_json:
            payload = json.loads(generation.summary_json)
            data_yaml_value = payload.get('training_data_yaml')
            cache_value = payload.get('dataset_cache_dir')
            if payload.get('runtime_run_dir'):
                base_payload['original_runtime_run_dir'] = payload.get('runtime_run_dir')
            if payload.get('runtime_latest_dir'):
                base_payload['original_runtime_latest_dir'] = payload.get('runtime_latest_dir')
            if data_yaml_value and Path(data_yaml_value).exists():
                return {**base_payload, 'dataset_cache_dir': cache_value or str(Path(data_yaml_value).parent), 'training_data_yaml': data_yaml_value}
    except Exception:
        pass
    return None


def _restore_dataset_cache_to_runtime(cache: dict[str, Any], training_run_id: int) -> dict[str, Any]:
    """Copy the persistent the workspace dataset cache back to runtime disk for faster resume.

    The the workspace cache is the durable source of truth. The runtime copy is temporary
    and can be recreated after every runtime restart. The data.yaml is rewritten so
    YOLO trains from the runtime path.
    """
    cache_dir = Path(str(cache.get('dataset_cache_dir') or '')).resolve()
    if not cache_dir.exists():
        raise FileNotFoundError(f'the workspace dataset cache not found: {cache_dir}')

    runtime_target_value = cache.get('original_runtime_run_dir')
    if runtime_target_value:
        runtime_dir = Path(str(runtime_target_value))
    else:
        runtime_dir = Path(settings.synthetic_runtime_root) / 'synthetic_temp' / f'resumed_run_{int(training_run_id):06d}'

    if runtime_dir.exists():
        shutil.rmtree(runtime_dir)
    runtime_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(cache_dir, runtime_dir)

    class_mapping_path = runtime_dir / 'class_mapping.csv'
    names: list[str] = []
    if class_mapping_path.exists():
        try:
            with class_mapping_path.open('r', encoding='utf-8') as f:
                rows = list(csv.DictReader(f))
            rows = sorted(rows, key=lambda row: int(row.get('class_id', 0)))
            names = [str(row.get('item_name', f'class_{idx}')) for idx, row in enumerate(rows)]
        except Exception:
            names = []
    yaml_text = 'path: ' + str(runtime_dir).replace('\\', '/') + '\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n'
    for idx, name in enumerate(names):
        yaml_text += f'  {idx}: "{name}"\n'
    if names:
        (runtime_dir / 'data.yaml').write_text(yaml_text, encoding='utf-8')

    return {
        **cache,
        'runtime_run_dir': str(runtime_dir),
        'runtime_latest_dir': str(runtime_dir),
        'training_data_yaml': str(runtime_dir / 'data.yaml'),
        'restored_from_dataset_cache': True,
        'dataset_cache_dir': str(cache_dir),
    }


def get_resumable_training_runs(db, limit: int = 5) -> dict[str, Any]:
    """Return interrupted runs that have both a checkpoint and cached dataset."""
    interrupted_statuses = {
        'interrupted_runtime_restart',
        'model_training_failed',
        'model_update_failed',
        'model_validation_running',
        'model_training_running',
    }
    rows = db.query(TrainingRun).filter(TrainingRun.status.in_(interrupted_statuses)).order_by(TrainingRun.training_run_id.desc()).limit(max(1, min(20, int(limit)))).all()
    resumable = []
    for row in rows:
        cache = _dataset_cache_for_training_run(db, row)
        checkpoint = _latest_checkpoint_for_training_run(int(row.training_run_id))
        can_resume = bool(cache and checkpoint)
        resumable.append({
            'training_run_id': row.training_run_id,
            'status': row.status,
            'started_at': row.started_at,
            'completed_at': row.completed_at,
            'notes': row.notes,
            'can_resume': can_resume,
            'dataset_cache': cache,
            'checkpoint': checkpoint,
            'last_epoch': checkpoint.get('last_epoch') if checkpoint else None,
            'epochs_cap': int(settings.yolo_epochs),
            'resume_message': (f"Training paused around epoch {checkpoint.get('last_epoch')}/{int(settings.yolo_epochs)}." if checkpoint and checkpoint.get('last_epoch') is not None else 'Interrupted run detected.'),
        })
    return {'resumable_runs': resumable, 'latest_resumable': next((r for r in resumable if r.get('can_resume')), None)}


def create_resume_job(actor_user_id: int | None, training_run_id: int) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:12]
    job = {
        'job_id': job_id,
        'status': 'queued',
        'created_at': _now_iso(),
        'started_at': None,
        'updated_at': _now_iso(),
        'last_heartbeat_at': _now_iso(),
        'heartbeat_count': 0,
        'step_index': 2,
        'step_name': 'Model Training and Validation',
        'overall_percent': 25,
        'current_step_percent': 0,
        'current_action': f'Queued resume job for training run {training_run_id}.',
        'heartbeat_warning_seconds': int(settings.job_heartbeat_warning_seconds),
        'heartbeat_timeout_seconds': int(settings.job_heartbeat_timeout_seconds),
        'steps': MODEL_UPDATE_STEPS,
        'logs': [f'Queued resume job for training run {training_run_id}.'],
        'summary': None,
        'error': None,
        'actor_user_id': actor_user_id,
        'resume_training_run_id': int(training_run_id),
        'requested_batch_size': int(settings.yolo_batch_size),
        'runtime': get_runtime_info(),
    }
    with JOBS_LOCK:
        JOBS[job_id] = job
    return job


def _clean_action_for_user(action: str | None) -> str | None:
    """Convert backend/YOLO status text into a shorter user-facing message."""
    if not action:
        return action
    text_value = str(action)
    # Keep explicit failure text intact enough to debug.
    if text_value.lower().startswith(('failed:', 'resume failed:')):
        return text_value
    replacements = [
        ('YOLO handoff complete. Waiting for Ultralytics to create the run folder, load weights, scan labels, and build dataloaders.',
         'Preparing YOLO training files. This may take a few minutes before the first epoch appears.'),
        ('YOLO model object loaded. Preparing callbacks, dataloaders, labels, and training monitor.',
         'YOLO model loaded. Preparing labels, data loader, and progress monitor.'),
        ('Training completed. Running final validation metrics.',
         'Training completed. Running final validation metrics.'),
        ('Model training and validation completed.',
         'Model training and validation completed.'),
    ]
    for old, new in replacements:
        if text_value == old:
            return new
    # Remove very long paths from recurring checkpoint messages.
    if text_value.startswith('YOLO checkpoint file updated:'):
        return 'Model file updated.'
    if text_value.startswith('Checkpoint save event detected'):
        return text_value.split('. Resume checkpoint directory:')[0] + '.'
    if text_value.startswith('YOLO results.csv update:'):
        return text_value.replace('YOLO results.csv update:', 'Training update:')
    if text_value.startswith('YOLO monitor alive:'):
        return 'Training is active. Waiting for the next training update.'
    if ' in /content/' in text_value:
        text_value = text_value.split(' in /content/')[0] + '.'
    if len(text_value) > 220:
        return text_value[:217].rstrip() + '...'
    return text_value


def update_job(job_id: str, **updates: Any) -> None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return

        updates = {k: v for k, v in updates.items() if v is not None}

        # Keep training progress monotonic. During resume, Ultralytics callbacks,
        # results.csv, and checkpoint files can report different counters. The UI
        # should never jump backward; lower counters are kept only as monitor fields.
        existing_epoch = job.get('epoch')
        incoming_epoch = updates.get('epoch')
        try:
            existing_epoch_int = int(existing_epoch) if existing_epoch is not None else None
        except Exception:
            existing_epoch_int = None
        try:
            incoming_epoch_int = int(incoming_epoch) if incoming_epoch is not None else None
        except Exception:
            incoming_epoch_int = None

        lower_epoch_update = False
        if incoming_epoch_int is not None and existing_epoch_int is not None and incoming_epoch_int < existing_epoch_int:
            lower_epoch_update = True
            updates['monitor_epoch'] = incoming_epoch_int
            updates.pop('epoch', None)
            # Do not let a lower results.csv row count pull the bars backward.
            updates.pop('current_step_percent', None)
            updates.pop('overall_percent', None)
            if updates.get('yolo_monitor_state') == 'epoch_completed_from_results_csv':
                updates['yolo_monitor_state'] = 'monitor_seen_lower_counter_ignored'
                # Keep the monitor detail in data fields only. Do not replace the
                # user-facing message with a lower counter during resumed runs.
                updates.pop('current_action', None)

        # Let explicit epoch checkpoints advance the visible epoch when they are ahead.
        checkpoint_epoch = updates.get('checkpoint_saved_epoch')
        try:
            checkpoint_epoch_int = int(checkpoint_epoch) if checkpoint_epoch is not None else None
        except Exception:
            checkpoint_epoch_int = None
        if checkpoint_epoch_int is not None:
            previous_checkpoint = job.get('checkpoint_saved_epoch')
            try:
                previous_checkpoint_int = int(previous_checkpoint) if previous_checkpoint is not None else None
            except Exception:
                previous_checkpoint_int = None
            if previous_checkpoint_int is not None and checkpoint_epoch_int < previous_checkpoint_int:
                updates['monitor_checkpoint_epoch'] = checkpoint_epoch_int
                updates.pop('checkpoint_saved_epoch', None)
            elif existing_epoch_int is not None and checkpoint_epoch_int > existing_epoch_int:
                updates['epoch'] = checkpoint_epoch_int
                epochs_total = int(updates.get('epochs') or job.get('epochs') or settings.yolo_epochs)
                step_pct = round((checkpoint_epoch_int / max(1, epochs_total)) * 100, 2)
                updates['current_step_percent'] = max(float(job.get('current_step_percent') or 0), step_pct)
                updates['overall_percent'] = max(float(job.get('overall_percent') or 0), round(25 + step_pct * 0.25, 2))

        # Overall progress should never go backwards inside a job.
        if 'overall_percent' in updates:
            try:
                incoming_overall = float(updates.get('overall_percent') or 0)
                existing_overall = float(job.get('overall_percent') or 0)
                if incoming_overall < existing_overall and updates.get('status') not in {'failed', 'stalled', 'disconnected'}:
                    updates.pop('overall_percent', None)
            except Exception:
                pass
        if 'current_step_percent' in updates and updates.get('step_index', job.get('step_index')) == job.get('step_index'):
            try:
                incoming_step_pct = float(updates.get('current_step_percent') or 0)
                existing_step_pct = float(job.get('current_step_percent') or 0)
                if incoming_step_pct < existing_step_pct and updates.get('status') not in {'failed', 'stalled', 'disconnected'}:
                    updates.pop('current_step_percent', None)
            except Exception:
                pass

        if 'current_action' in updates:
            updates['current_action'] = _clean_action_for_user(updates.get('current_action'))

        job.update(updates)
        now = _now_iso()
        if job.get('status') == 'running' and not job.get('started_at'):
            job['started_at'] = now
        job['updated_at'] = now
        job['last_heartbeat_at'] = now
        job['heartbeat_count'] = int(job.get('heartbeat_count') or 0) + 1
        if 'memory' not in updates:
            try:
                job['memory'] = _current_memory()
            except Exception:
                pass
            if job.get('step_index') == 2:
                last_progress = job.get('last_training_progress_at') or job.get('updated_at') or job.get('started_at')
                age = _seconds_since_iso(last_progress)
                if age is not None:
                    job['training_progress_age_seconds'] = round(age, 1)
                    job['training_alive_hint'] = (
                        f'Training is active. Last update was {_format_elapsed(age)} ago.'
                    )
                    last_alive_log_at = _seconds_since_iso(job.get('last_alive_log_at'))
                    if last_alive_log_at is None or last_alive_log_at >= int(settings.yolo_training_alive_log_seconds):
                        job['last_alive_log_at'] = now
                        logs = job.setdefault('logs', [])
                        alive_line = job['training_alive_hint']
                        if not logs or logs[-1] != alive_line:
                            logs.append(alive_line)
                            del logs[:-100]
        # Track explicit training progress separately from the generic heartbeat.
        if updates.get('step_index') == 2 or job.get('step_index') == 2:
            if any(k in updates for k in ['epoch', 'checkpoint_saved_epoch', 'batch_index', 'current_step_percent']) and not lower_epoch_update:
                job['last_training_progress_at'] = now
        action = updates.get('current_action')
        if action:
            logs = job.setdefault('logs', [])
            if not logs or logs[-1] != action:
                logs.append(action)
                del logs[:-100]


def _heartbeat_loop(job_id: str) -> None:
    interval = max(2, int(settings.job_heartbeat_interval_seconds))
    while True:
        time.sleep(interval)
        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if not job or job.get('status') not in {'queued', 'running'}:
                return
            now = _now_iso()
            job['last_heartbeat_at'] = now
            job['heartbeat_count'] = int(job.get('heartbeat_count') or 0) + 1
            try:
                job['memory'] = _current_memory()
            except Exception:
                pass
            if job.get('step_index') == 2:
                last_progress = job.get('last_training_progress_at') or job.get('updated_at') or job.get('started_at')
                age = _seconds_since_iso(last_progress)
                if age is not None:
                    job['training_progress_age_seconds'] = round(age, 1)
                    job['training_alive_hint'] = (
                        f'Training is active. Last update was {_format_elapsed(age)} ago.'
                    )
                    last_alive_log_at = _seconds_since_iso(job.get('last_alive_log_at'))
                    if last_alive_log_at is None or last_alive_log_at >= int(settings.yolo_training_alive_log_seconds):
                        job['last_alive_log_at'] = now
                        logs = job.setdefault('logs', [])
                        alive_line = job['training_alive_hint']
                        if not logs or logs[-1] != alive_line:
                            logs.append(alive_line)
                            del logs[:-140]


def start_model_update_job(job_id: str, actor_user_id: int | None) -> None:
    def runner():
        from cv_pipeline.synthetic_dataset_generator import generate_synthetic_dataset
        from backend.app.services.model_training_service import train_yolov8_standard

        db = SessionLocal()
        dataset_summary = None
        training_run_id = None
        try:
            actor = None
            if actor_user_id is not None:
                actor = db.query(AdminUser).filter(AdminUser.user_id == actor_user_id).first()

            update_job(
                job_id,
                status='running',
                step_index=1,
                step_name='Generating Data',
                current_action='Started synthetic dataset generation on runtime disk.',
                overall_percent=0,
                current_step_percent=0,
            )

            def callback(event: dict[str, Any]) -> None:
                update_job(job_id, **event)

            dataset_summary = generate_synthetic_dataset(db, actor=actor, progress_callback=callback)
            training_run_id = int(dataset_summary['training_run_id'])
            update_job(
                job_id,
                status='running',
                step_index=2,
                step_name='Model Training and Validation',
                overall_percent=25,
                current_step_percent=0,
                current_action=(
                    'Synthetic dataset ready. the workspace cache and documentation outputs are saved. '
                    'Training will use the runtime-disk dataset path for speed while the the workspace cache remains available for resume.'
                ),
                dataset_summary=dataset_summary,
            )
            training_summary = train_yolov8_standard(db, training_run_id, dataset_summary, actor=actor, progress_callback=callback, requested_batch_size=JOBS.get(job_id, {}).get('requested_batch_size'))
            update_job(
                job_id,
                status='completed',
                step_index=4,
                step_name='Saving Model',
                overall_percent=100,
                current_step_percent=100,
                current_action='Model update completed. Model artifacts, checkpoints, and dataset cache are saved to the project workspace.',
                summary=training_summary,
            )
        except Exception as exc:
            try:
                if training_run_id is not None:
                    run = db.query(TrainingRun).filter(TrainingRun.training_run_id == int(training_run_id)).first()
                    if run is not None:
                        run.status = 'model_update_failed'
                        run.notes = str(exc)
                        db.commit()
            except Exception:
                pass
            update_job(
                job_id,
                status='failed',
                error=str(exc),
                current_action=f'Failed: {exc}',
            )
        finally:
            db.close()

    heartbeat_thread = Thread(target=_heartbeat_loop, args=(job_id,), name=f'smartymart-model-heartbeat-{job_id}', daemon=True)
    heartbeat_thread.start()
    thread = Thread(target=runner, name=f'smartymart-model-update-{job_id}', daemon=True)
    thread.start()




def start_resume_training_job(job_id: str, actor_user_id: int | None, training_run_id: int) -> None:
    def runner():
        from backend.app.services.model_training_service import train_yolov8_standard

        db = SessionLocal()
        try:
            actor = None
            if actor_user_id is not None:
                actor = db.query(AdminUser).filter(AdminUser.user_id == actor_user_id).first()
            run = db.query(TrainingRun).filter(TrainingRun.training_run_id == int(training_run_id)).first()
            if run is None:
                raise ValueError(f'Training run {training_run_id} was not found.')
            update_job(
                job_id,
                status='running',
                step_index=2,
                step_name='Model Training and Validation',
                overall_percent=25,
                current_step_percent=0,
                current_action=f'Locating cached dataset and saved YOLO checkpoints for training run {training_run_id}.',
            )
            cache = _dataset_cache_for_training_run(db, run)
            checkpoint = _latest_checkpoint_for_training_run(int(training_run_id))
            if not cache:
                raise ValueError('Cannot resume because the the workspace dataset cache was not found.')
            if not checkpoint:
                raise ValueError('Cannot resume because no YOLO last.pt or epoch checkpoint was found.')

            update_job(
                job_id,
                status='running',
                step_index=2,
                step_name='Model Training and Validation',
                overall_percent=25,
                current_step_percent=0,
                current_action=(
                    f"Selected checkpoint {checkpoint['checkpoint_name']} from {checkpoint.get('checkpoint_source')}; "
                    f"approximately epoch {checkpoint.get('last_epoch') or '?'} / {int(settings.yolo_epochs)}."
                ),
                resume_checkpoint=checkpoint,
                dataset_cache=cache,
            )
            update_job(
                job_id,
                status='running',
                step_index=2,
                step_name='Model Training and Validation',
                overall_percent=25,
                current_step_percent=0,
                current_action=f"Restoring the workspace dataset cache to runtime disk before resume: {cache.get('dataset_cache_dir')}",
            )
            runtime_cache = _restore_dataset_cache_to_runtime(cache, int(training_run_id))
            update_job(
                job_id,
                status='running',
                step_index=2,
                step_name='Model Training and Validation',
                overall_percent=25,
                current_step_percent=0,
                current_action=f"Cached dataset restored to runtime path: {runtime_cache.get('runtime_run_dir')}. Loading checkpoint next.",
                dataset_cache=runtime_cache,
            )
            dataset_summary = {
                'training_run_id': int(training_run_id),
                'status': 'resume_from_cached_dataset',
                'dataset_cache_dir': runtime_cache.get('dataset_cache_dir'),
                'training_data_yaml': runtime_cache.get('training_data_yaml'),
                'runtime_latest_dir': runtime_cache.get('runtime_latest_dir'),
                'runtime_run_dir': runtime_cache.get('runtime_run_dir'),
                'resume_checkpoint': checkpoint,
            }
            training_summary = train_yolov8_standard(
                db,
                int(training_run_id),
                dataset_summary,
                actor=actor,
                progress_callback=lambda event: update_job(job_id, **event),
                requested_batch_size=JOBS.get(job_id, {}).get('requested_batch_size'),
                resume_checkpoint_path=checkpoint['checkpoint_path'],
            )
            update_job(
                job_id,
                status='completed',
                step_index=4,
                step_name='Saving Model',
                overall_percent=100,
                current_step_percent=100,
                current_action='Resume training completed. Model artifacts saved to the project workspace.',
                summary=training_summary,
            )
        except Exception as exc:
            try:
                run = db.query(TrainingRun).filter(TrainingRun.training_run_id == int(training_run_id)).first()
                if run is not None:
                    run.status = 'resume_training_failed'
                    run.notes = str(exc)
                    db.commit()
            except Exception:
                pass
            update_job(job_id, status='failed', error=str(exc), current_action=f'Resume failed: {exc}')
        finally:
            db.close()

    heartbeat_thread = Thread(target=_heartbeat_loop, args=(job_id,), name=f'smartymart-resume-heartbeat-{job_id}', daemon=True)
    heartbeat_thread.start()
    thread = Thread(target=runner, name=f'smartymart-resume-training-{job_id}', daemon=True)
    thread.start()

# Backward-compatible name used by older routes.
def start_synthetic_generation_job(job_id: str, actor_user_id: int | None) -> None:
    start_model_update_job(job_id, actor_user_id)
