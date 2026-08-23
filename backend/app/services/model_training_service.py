from __future__ import annotations

from datetime import datetime
import time
from pathlib import Path
from typing import Any
import csv
import json
import shutil
import traceback
from threading import Event, Thread

from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.app.config import settings
from backend.app.models import (
    Item,
    ModelVersion,
    ModelClassMetric,
    ModelTrainingArtifact,
    InferenceSetting,
    TrainingRun,
)
from backend.app.services.log_service import health_log, action_log


def _now_stamp() -> str:
    return datetime.now().strftime('%Y%m%d_%H%M%S')


def _as_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        if hasattr(value, 'item'):
            return float(value.item())
        return float(value)
    except Exception:
        return None


def _json_safe(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if hasattr(value, 'tolist'):
        return value.tolist()
    if hasattr(value, 'item'):
        return value.item()
    return str(value)


def _runtime_memory_snapshot() -> dict[str, Any]:
    result: dict[str, Any] = {}
    try:
        import psutil  # type: ignore
        vm = psutil.virtual_memory()
        result['ram_total_gb'] = round(vm.total / (1024**3), 2)
        result['ram_used_gb'] = round(vm.used / (1024**3), 2)
        result['ram_available_gb'] = round(vm.available / (1024**3), 2)
        result['ram_percent'] = vm.percent
    except Exception as exc:
        result['ram_error'] = str(exc)
    try:
        import torch  # type: ignore
        if torch.cuda.is_available():
            result['gpu_total_gb'] = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
            result['gpu_allocated_gb'] = round(torch.cuda.memory_allocated(0) / (1024**3), 2)
            result['gpu_reserved_gb'] = round(torch.cuda.memory_reserved(0) / (1024**3), 2)
            result['gpu_name'] = torch.cuda.get_device_name(0)
    except Exception as exc:
        result['gpu_error'] = str(exc)
    return result




def _format_elapsed(seconds: float | int | None) -> str:
    try:
        total = max(0, int(float(seconds or 0)))
    except Exception:
        total = 0
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f'{hours}h {minutes}m {secs}s'
    if minutes:
        return f'{minutes}m {secs}s'
    return f'{secs}s'


def _read_completed_epoch_from_results(results_csv: Path) -> int | None:
    """Return latest completed YOLO epoch based on results.csv row count.

    Ultralytics writes one data row per completed epoch. Some versions include an
    explicit epoch column and some do not, so row count is the most portable signal.
    """
    if not results_csv.exists():
        return None
    try:
        with results_csv.open('r', encoding='utf-8') as f:
            row_count = max(0, sum(1 for _ in f) - 1)
        return row_count if row_count > 0 else None
    except Exception:
        return None


def _latest_checkpoint_snapshot(weights_dir: Path) -> dict[str, Any]:
    import re

    latest_epoch: int | None = None
    latest_epoch_path: Path | None = None
    latest_epoch_mtime = 0.0
    if weights_dir.exists():
        for path in weights_dir.glob('epoch*.pt'):
            match = re.search(r'epoch(\d+)\.pt$', path.name)
            if not match:
                continue
            try:
                epoch_no = int(match.group(1))
                mtime = path.stat().st_mtime
            except Exception:
                continue
            if latest_epoch_path is None or (epoch_no, mtime) > (latest_epoch or 0, latest_epoch_mtime):
                latest_epoch = epoch_no
                latest_epoch_path = path
                latest_epoch_mtime = mtime

    last_pt = weights_dir / 'last.pt'
    best_pt = weights_dir / 'best.pt'
    payload: dict[str, Any] = {
        'latest_epoch_checkpoint': latest_epoch,
        'latest_epoch_checkpoint_path': str(latest_epoch_path) if latest_epoch_path else None,
        'latest_epoch_checkpoint_name': latest_epoch_path.name if latest_epoch_path else None,
        'latest_epoch_checkpoint_mtime': latest_epoch_mtime or None,
        'last_pt_path': str(last_pt) if last_pt.exists() else None,
        'last_pt_mtime': last_pt.stat().st_mtime if last_pt.exists() else None,
        'best_pt_path': str(best_pt) if best_pt.exists() else None,
        'best_pt_mtime': best_pt.stat().st_mtime if best_pt.exists() else None,
    }
    newest_path = None
    newest_mtime = 0.0
    for candidate in [latest_epoch_path, last_pt if last_pt.exists() else None, best_pt if best_pt.exists() else None]:
        if candidate is None:
            continue
        try:
            mtime = candidate.stat().st_mtime
        except Exception:
            continue
        if mtime >= newest_mtime:
            newest_mtime = mtime
            newest_path = candidate
    payload['latest_checkpoint_name'] = newest_path.name if newest_path else None
    payload['latest_checkpoint_path'] = str(newest_path) if newest_path else None
    payload['latest_checkpoint_mtime'] = newest_mtime or None
    return payload


def _start_yolo_artifact_monitor(
    *,
    expected_train_dir: Path,
    epochs: int,
    batch_size: int,
    save_period: int,
    train_started_monotonic: float,
    emit,
    stop_event: Event,
) -> Thread:
    """Monitor YOLO files while model.train() owns the process.

    This gives the UI independent proof of progress even when Ultralytics callbacks
    are quiet while building dataloaders, loading weights, validating, or saving.
    """
    interval = max(5, int(settings.yolo_training_progress_log_seconds))
    alive_interval = max(interval, int(settings.yolo_training_alive_log_seconds))

    def loop() -> None:
        last_epoch_seen: int | None = None
        last_checkpoint_key: tuple[str | None, float | None] | None = None
        last_verbose_emit = 0.0
        last_epoch_change_at = time.monotonic()
        startup_messages_sent = set()
        while not stop_event.is_set():
            try:
                now = time.monotonic()
                elapsed_seconds = round(now - train_started_monotonic, 1)
                if not expected_train_dir.exists() and 'waiting_for_dir' not in startup_messages_sent:
                    startup_messages_sent.add('waiting_for_dir')
                    emit(
                        status='running',
                        step_index=2,
                        step_name='Model Training and Validation',
                        current_action=(
                            'Preparing YOLO training files. This may take a few minutes before the first epoch appears.'
                        ),
                        elapsed_seconds=elapsed_seconds,
                        yolo_monitor_state='waiting_for_run_dir',
                        memory=_runtime_memory_snapshot(),
                    )
                results_csv = expected_train_dir / 'results.csv'
                weights_dir = expected_train_dir / 'weights'
                completed_epoch = _read_completed_epoch_from_results(results_csv)
                checkpoint = _latest_checkpoint_snapshot(weights_dir)
                checkpoint_key = (checkpoint.get('latest_checkpoint_name'), checkpoint.get('latest_checkpoint_mtime'))

                if completed_epoch is not None and completed_epoch != last_epoch_seen:
                    last_epoch_seen = completed_epoch
                    last_epoch_change_at = now
                    step_pct = round((completed_epoch / max(1, epochs)) * 100, 2)
                    overall = round(25 + step_pct * 0.25, 2)
                    emit(
                        status='running',
                        step_index=2,
                        step_name='Model Training and Validation',
                        current_step_percent=step_pct,
                        overall_percent=overall,
                        current_action=(
                            f'Epoch {completed_epoch}/{epochs} completed. '
                            f'Elapsed: {_format_elapsed(elapsed_seconds)}.'
                        ),
                        elapsed_seconds=elapsed_seconds,
                        epoch=completed_epoch,
                        epochs=epochs,
                        batch_size=batch_size,
                        yolo_results_csv=str(results_csv),
                        yolo_monitor_state='epoch_completed_from_results_csv',
                        memory=_runtime_memory_snapshot(),
                    )

                if checkpoint_key != last_checkpoint_key and checkpoint.get('latest_checkpoint_name'):
                    last_checkpoint_key = checkpoint_key
                    emit(
                        status='running',
                        step_index=2,
                        step_name='Model Training and Validation',
                        current_action=(
                            f"Model file updated: {checkpoint.get('latest_checkpoint_name')}."
                        ),
                        checkpoint_saved_epoch=checkpoint.get('latest_epoch_checkpoint'),
                        checkpoint_path=checkpoint.get('latest_checkpoint_path'),
                        latest_checkpoint=checkpoint,
                        elapsed_seconds=elapsed_seconds,
                        yolo_monitor_state='checkpoint_file_updated',
                        memory=_runtime_memory_snapshot(),
                    )

                if now - last_verbose_emit >= alive_interval:
                    last_verbose_emit = now
                    stale_for = now - last_epoch_change_at
                    latest = checkpoint.get('latest_checkpoint_name') or 'none yet'
                    epoch_text = f'{last_epoch_seen}/{epochs}' if last_epoch_seen is not None else f'no completed epoch recorded yet / {epochs}'
                    emit(
                        status='running',
                        step_index=2,
                        step_name='Model Training and Validation',
                        current_action=(
                            f'Training is active. Latest model file: {latest}; waiting {_format_elapsed(stale_for)} for the next training update.'
                        ),
                        elapsed_seconds=elapsed_seconds,
                        epoch=last_epoch_seen,
                        epochs=epochs,
                        latest_checkpoint=checkpoint,
                        yolo_monitor_state='alive_file_monitor',
                        training_progress_stale_seconds=round(stale_for, 1),
                        memory=_runtime_memory_snapshot(),
                    )
            except Exception as exc:
                try:
                    emit(
                        status='running',
                        step_index=2,
                        step_name='Model Training and Validation',
                        current_action='Progress monitor is waiting for YOLO output files.',
                        yolo_monitor_state='monitor_warning',
                    )
                except Exception:
                    pass
            stop_event.wait(interval)

    thread = Thread(target=loop, name='smartymart-yolo-artifact-monitor', daemon=True)
    thread.start()
    return thread

def detect_torch_device() -> dict[str, Any]:
    try:
        import torch  # type: ignore
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return {
                'device_arg': 0,
                'device_type': 'CUDA',
                'device_name': torch.cuda.get_device_name(0),
                'status_color': 'green',
                'status_label': 'GPU available',
                'memory_total_gb': round(props.total_memory / (1024**3), 2),
            }
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return {
                'device_arg': 'mps',
                'device_type': 'MPS',
                'device_name': 'Apple Metal Performance Shaders',
                'status_color': 'yellow',
                'status_label': 'MPS available',
                'memory_total_gb': None,
            }
    except Exception:
        pass
    return {
        'device_arg': 'cpu',
        'device_type': 'CPU',
        'device_name': 'CPU runtime',
        'status_color': 'red',
        'status_label': 'CPU only',
        'memory_total_gb': None,
    }


def _power_of_two_at_most(value: int) -> int:
    value = max(1, int(value))
    power = 1
    while power * 2 <= value:
        power *= 2
    return power


def initial_batch_candidates(device_info: dict[str, Any], requested_override: int | None = None) -> list[int]:
    """Start from the configured batch size and fall back by powers of two.

    SMARTYMART_YOLO_BATCH_SIZE or a UI override is the requested starting point.
    SMARTYMART_YOLO_BATCH_CAP is a hard upper bound.
    CPU training is supported but defaults to a safer CPU cap.
    If memory fails, training retries with half the previous batch: 128, 64, 32, ...
    """
    cap = max(1, int(settings.yolo_batch_cap))
    requested = max(1, int(requested_override or settings.yolo_batch_size))
    if str(device_info.get('device_type', '')).upper() == 'CPU':
        # CPU training still uses mini-batches internally, but it is not GPU-parallel.
        # For stability on CPU fallback, batch=1 is used.
        return [1]
    start = _power_of_two_at_most(min(requested, cap))
    candidates: list[int] = []
    batch = start
    while batch >= 1:
        candidates.append(batch)
        batch //= 2
    return candidates or [1]


def _copy_if_exists(src: Path, dst: Path, artifacts: list[dict[str, str]], artifact_type: str) -> None:
    if src.exists() and src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        artifacts.append({'artifact_type': artifact_type, 'artifact_path': str(dst)})


def _copy_dir_if_exists(src: Path, dst: Path, artifacts: list[dict[str, str]], artifact_type: str) -> None:
    if src.exists() and src.is_dir():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        artifacts.append({'artifact_type': artifact_type, 'artifact_path': str(dst)})


def _read_class_mapping(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open('r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                rows.append({'class_id': int(row['class_id']), 'item_id': int(row['item_id']), 'item_name': row['item_name']})
            except Exception:
                pass
    return rows


def _metric_array(metric_box: Any, attr_names: list[str]) -> list[float | None] | None:
    for attr in attr_names:
        value = getattr(metric_box, attr, None)
        if value is None:
            continue
        try:
            if hasattr(value, 'tolist'):
                value = value.tolist()
            if isinstance(value, (list, tuple)):
                return [_as_float(v) for v in value]
        except Exception:
            pass
    return None


def _build_metric_payload(metrics: Any, class_mapping_rows: list[dict[str, Any]]) -> dict[str, Any]:
    box = getattr(metrics, 'box', None)
    if box is None:
        return {'global': {}, 'per_class': []}

    global_metrics = {
        'precision': _as_float(getattr(box, 'mp', None)),
        'recall': _as_float(getattr(box, 'mr', None)),
        'map50': _as_float(getattr(box, 'map50', None)),
        'map5095': _as_float(getattr(box, 'map', None)),
    }

    map5095s = _metric_array(box, ['maps'])
    map50s = _metric_array(box, ['ap50', 'map50s'])
    ps = _metric_array(box, ['p', 'precision'])
    rs = _metric_array(box, ['r', 'recall'])

    per_class: list[dict[str, Any]] = []
    for row in class_mapping_rows:
        cid = int(row['class_id'])
        item_id = int(row['item_id'])
        name = str(row['item_name'])
        map50 = map50s[cid] if map50s and cid < len(map50s) else global_metrics['map50']
        map5095 = map5095s[cid] if map5095s and cid < len(map5095s) else global_metrics['map5095']
        precision = ps[cid] if ps and cid < len(ps) else global_metrics['precision']
        recall = rs[cid] if rs and cid < len(rs) else global_metrics['recall']
        confidence = map50 if map50 is not None else map5095
        per_class.append({
            'class_id': cid,
            'item_id': item_id,
            'class_name': name,
            'precision': precision,
            'recall': recall,
            'map50': map50,
            'map5095': map5095,
            'confidence_score': confidence,
        })
    return {'global': global_metrics, 'per_class': per_class}


def save_inference_settings(db: Session) -> None:
    defaults = {
        'confidence_threshold': str(settings.yolo_conf_threshold),
        'iou_threshold': str(settings.yolo_iou_threshold),
        'stable_detection_seconds': str(settings.yolo_stable_detection_seconds),
        'active_model_name': settings.yolo_model_name,
    }
    for key, value in defaults.items():
        row = db.query(InferenceSetting).filter(InferenceSetting.setting_key == key).first()
        if row is None:
            db.add(InferenceSetting(setting_key=key, setting_value=value))
        else:
            row.setting_value = value


def train_yolov8_standard(
    db: Session,
    training_run_id: int,
    dataset_summary: dict[str, Any],
    actor: Any = None,
    progress_callback=None,
    requested_batch_size: int | None = None,
    resume_checkpoint_path: str | None = None,
) -> dict[str, Any]:
    """Run one standard YOLOv8n training configuration and save model artifacts to the workspace.

    No hyperparameter tuning is performed. The only adaptive behavior is batch-size
    fallback to prevent GPU/CPU memory failure.
    """
    def emit(**kwargs):
        if progress_callback is not None:
            try:
                progress_callback(kwargs)
            except Exception:
                pass

    run = db.query(TrainingRun).filter(TrainingRun.training_run_id == training_run_id).first()
    if run is None:
        run = TrainingRun(training_run_id=training_run_id, status='training_started')
        db.add(run)
        db.commit()

    run.status = 'model_training_running'
    run.notes = 'YOLO training has started. If the backend runtime disconnects, restart the app; this run will be marked interrupted on startup.'
    db.commit()

    emit(
        status='running',
        step_index=2,
        step_name='Model Training and Validation',
        current_step_percent=0,
        overall_percent=25,
        current_action='Loading Ultralytics YOLO and PyTorch libraries.',
    )
    try:
        from ultralytics import YOLO  # type: ignore
        import torch  # type: ignore
    except Exception as exc:
        run.status = 'model_training_failed'
        run.notes = 'ultralytics/torch import failed: ' + str(exc)
        db.commit()
        raise RuntimeError('ultralytics/torch is not available. Install the required Python dependencies first. Original error: ' + str(exc))

    timestamp = _now_stamp()
    train_started_monotonic = time.monotonic()
    runtime_run_dir_value = dataset_summary.get('runtime_run_dir') or dataset_summary.get('runtime_latest_dir') or ''
    runtime_dataset_root = Path(runtime_run_dir_value) if runtime_run_dir_value else Path('')
    # Prefer the fast runtime dataset when available, but keep the the workspace
    # cache path in dataset_summary so interrupted jobs remain resumable.
    runtime_yaml_candidates = []
    if dataset_summary.get('runtime_run_dir'):
        runtime_yaml_candidates.append(Path(str(dataset_summary.get('runtime_run_dir'))) / 'data.yaml')
    if dataset_summary.get('runtime_latest_dir'):
        runtime_yaml_candidates.append(Path(str(dataset_summary.get('runtime_latest_dir'))) / 'data.yaml')
    runtime_data_yaml = next((candidate for candidate in runtime_yaml_candidates if candidate.exists()), None)
    training_data_yaml_value = dataset_summary.get('training_data_yaml') or dataset_summary.get('dataset_yaml')
    data_yaml = runtime_data_yaml or (Path(training_data_yaml_value) if training_data_yaml_value else runtime_dataset_root / 'data.yaml')
    if not data_yaml.exists():
        raise FileNotFoundError(f'YOLO data.yaml was not found at {data_yaml}')
    dataset_root_for_training = data_yaml.parent

    class_mapping_rows = _read_class_mapping(dataset_root_for_training / 'class_mapping.csv')
    device_info = detect_torch_device()
    device_arg = device_info['device_arg']
    emit(
        status='running',
        step_index=2,
        step_name='Model Training and Validation',
        current_step_percent=0,
        overall_percent=25,
        current_action=(
            f"Training dataset ready at {data_yaml}. Selected device: {device_info['device_type']} "
            f"({device_info.get('device_name', 'unknown')})."
        ),
        training_data_yaml=str(data_yaml),
        device=device_info,
        memory=_runtime_memory_snapshot(),
    )

    resume_checkpoint = Path(resume_checkpoint_path) if resume_checkpoint_path else None
    if resume_checkpoint is not None and not resume_checkpoint.exists():
        raise FileNotFoundError(f'Resume checkpoint was not found: {resume_checkpoint}')
    if resume_checkpoint is not None:
        # last.pt is expected under <yolo_project_dir>/<run_name>/weights/last.pt
        training_run_name = resume_checkpoint.parent.parent.name
        emit(
            status='running',
            step_index=2,
            step_name='Model Training and Validation',
            current_step_percent=0,
            overall_percent=25,
            current_action=f'Loading previous YOLO checkpoint weights from {resume_checkpoint}.',
            resume_checkpoint_path=str(resume_checkpoint),
        )
    else:
        training_run_name = f'run_{training_run_id}_{timestamp}'
        emit(
            status='running',
            step_index=2,
            step_name='Model Training and Validation',
            current_step_percent=0,
            overall_percent=25,
            current_action=f'Loading base YOLO model weights: {settings.yolo_model_name}.',
        )
    yolo_project_dir = Path(settings.yolo_project_dir)
    yolo_project_dir.mkdir(parents=True, exist_ok=True)

    model_dir = settings.project_root / settings.model_artifact_dir / training_run_name
    latest_model_dir = settings.project_root / settings.model_artifact_dir / 'latest'
    training_dir = settings.project_root / settings.training_artifact_dir / training_run_name
    model_dir.mkdir(parents=True, exist_ok=True)
    latest_model_dir.mkdir(parents=True, exist_ok=True)
    training_dir.mkdir(parents=True, exist_ok=True)

    training_config = {
        'workflow_release': 'v0',
        'training_run_id': training_run_id,
        'model_name': settings.yolo_model_name,
        'epochs': int(settings.yolo_epochs),
        'patience': int(settings.yolo_patience),
        'image_size': int(settings.yolo_imgsz),
        'requested_batch_size': int(requested_batch_size or settings.yolo_batch_size),
        'batch_cap': int(settings.yolo_batch_cap),
        'cpu_batch_size': int(settings.yolo_cpu_batch_size),
        'batch_fallback': 'power_of_two_halving',
        'save_period_epochs': int(settings.yolo_save_period),
        'resume_checkpoint_path': str(resume_checkpoint) if resume_checkpoint is not None else None,
        'resumable_dataset_cache_dir': dataset_summary.get('dataset_cache_dir'),
        'confidence_threshold': float(settings.yolo_conf_threshold),
        'iou_threshold': float(settings.yolo_iou_threshold),
        'stable_detection_seconds': float(settings.yolo_stable_detection_seconds),
        'device': device_info,
        'dataset_yaml': str(data_yaml),
        'runtime_dataset_root': str(runtime_dataset_root),
        'dataset_root_for_training': str(dataset_root_for_training),
        'training_data_yaml': str(data_yaml),
        'yolo_project_dir': str(yolo_project_dir),
        'notes': 'Single standard YOLOv8n configuration. No hyperparameter tuning. Batch size starts from SMARTYMART_YOLO_BATCH_SIZE and falls back by powers of two on memory/device failure. YOLO workspace is written to settings.yolo_project_dir so last.pt/best.pt can persist in the project workspace when configured in settings.',
    }
    (training_dir / 'training_config.json').write_text(json.dumps(_json_safe(training_config), indent=2), encoding='utf-8')

    emit(
        status='running',
        step_index=2,
        step_name='Model Training and Validation',
        current_step_percent=0,
        overall_percent=25,
        current_action=(f"Resuming YOLO training from {resume_checkpoint.name} on {device_info['device_type']}." if resume_checkpoint is not None else f"Starting YOLO training using {settings.yolo_model_name} on {device_info['device_type']}.") ,
        training_config=training_config,
    )

    batch_candidates = initial_batch_candidates(device_info, requested_batch_size)
    last_error: str | None = None
    train_result = None
    selected_batch = None
    train_dir = None
    epoch_log: list[dict[str, Any]] = []
    checkpoint_log: list[dict[str, Any]] = []
    last_batch_emit_at = 0.0
    save_period = int(settings.yolo_save_period)
    epoch_checkpoints_enabled = save_period > 0

    emit(
        status='running',
        step_index=2,
        step_name='Model Training and Validation',
        current_step_percent=0,
        overall_percent=25,
        current_action=('YOLO will maintain last.pt/best.pt during training. Extra epoch checkpoint files are disabled.' if not epoch_checkpoints_enabled else f'Checkpoint policy active: saving resumable YOLO checkpoints every {save_period} epochs.'),
        save_period_epochs=save_period,
    )

    for batch_size in batch_candidates:
        try:
            selected_batch = batch_size
            emit(
                status='running',
                step_index=2,
                step_name='Model Training and Validation',
                current_step_percent=0,
                overall_percent=25,
                current_action=f'Trying YOLO training with batch size {batch_size}.',
                batch_size=batch_size,
                memory=_runtime_memory_snapshot(),
            )
            if device_info.get('device_type') == 'CUDA':
                torch.cuda.empty_cache()

            emit(
                status='running',
                step_index=2,
                step_name='Model Training and Validation',
                current_step_percent=0,
                overall_percent=25,
                current_action=(
                    f'Loading saved YOLO checkpoint: {resume_checkpoint.name}.'
                    if resume_checkpoint is not None else
                    f'Loading base YOLO model: {settings.yolo_model_name}.'
                ),
                memory=_runtime_memory_snapshot(),
            )
            model = YOLO(str(resume_checkpoint)) if resume_checkpoint is not None else YOLO(settings.yolo_model_name)
            emit(
                status='running',
                step_index=2,
                step_name='Model Training and Validation',
                current_step_percent=0,
                overall_percent=25,
                current_action='YOLO model loaded. Preparing labels, data loader, and progress monitor.',
                memory=_runtime_memory_snapshot(),
            )

            def _emit_training_progress(trainer, label: str = 'Training'):
                nonlocal last_batch_emit_at
                try:
                    now_monotonic = time.monotonic()
                    interval = max(5, int(settings.yolo_training_progress_log_seconds))
                    if now_monotonic - last_batch_emit_at < interval:
                        return
                    last_batch_emit_at = now_monotonic
                    epoch = int(getattr(trainer, 'epoch', 0)) + 1
                    epochs = int(getattr(trainer, 'epochs', settings.yolo_epochs))
                    step_pct = round((epoch / max(1, epochs)) * 100, 2)
                    overall = round(25 + step_pct * 0.25, 2)
                    elapsed_seconds = round(time.monotonic() - train_started_monotonic, 1)
                    emit(
                        status='running',
                        step_index=2,
                        step_name='Model Training and Validation',
                        current_step_percent=step_pct,
                        overall_percent=overall,
                        current_action=f'Training epoch {epoch}/{epochs}. Batch: {batch_size}. Elapsed: {int(elapsed_seconds // 60)}m {int(elapsed_seconds % 60)}s.',
                        elapsed_seconds=elapsed_seconds,
                        epoch=epoch,
                        epochs=epochs,
                        batch_size=batch_size,
                        memory=_runtime_memory_snapshot(),
                    )
                except Exception:
                    pass

            def _epoch_callback(trainer):
                try:
                    epoch = int(getattr(trainer, 'epoch', 0)) + 1
                    epochs = int(getattr(trainer, 'epochs', settings.yolo_epochs))
                    step_pct = round((epoch / max(1, epochs)) * 100, 2)
                    overall = round(25 + step_pct * 0.25, 2)
                    snapshot = _runtime_memory_snapshot()
                    elapsed_seconds = round(time.monotonic() - train_started_monotonic, 1)
                    epoch_row = {'epoch': epoch, 'epochs': epochs, 'batch_size': batch_size, 'elapsed_seconds': elapsed_seconds, **snapshot}
                    epoch_log.append(epoch_row)
                    is_checkpoint_epoch = epoch_checkpoints_enabled and ((epoch % save_period == 0) or epoch == epochs)
                    action = f'Epoch {epoch}/{epochs} completed. Elapsed: {int(elapsed_seconds // 60)}m {int(elapsed_seconds % 60)}s.'
                    emit(
                        status='running',
                        step_index=2,
                        step_name='Model Training and Validation',
                        current_step_percent=step_pct,
                        overall_percent=overall,
                        current_action=action,
                        elapsed_seconds=elapsed_seconds,
                        epoch=epoch,
                        epochs=epochs,
                        batch_size=batch_size,
                        checkpoint_due=is_checkpoint_epoch,
                        save_period_epochs=save_period,
                        memory=snapshot,
                    )
                except Exception:
                    pass

            def _model_save_callback(trainer):
                try:
                    epoch = int(getattr(trainer, 'epoch', 0)) + 1
                    epochs = int(getattr(trainer, 'epochs', settings.yolo_epochs))
                    save_dir = Path(str(getattr(trainer, 'save_dir', train_dir or '')))
                    weights_dir = save_dir / 'weights'
                    checkpoint_candidates = sorted(weights_dir.glob(f'epoch{epoch}.pt')) + sorted(weights_dir.glob('last.pt')) + sorted(weights_dir.glob('best.pt'))
                    checkpoint_path = str(checkpoint_candidates[-1]) if checkpoint_candidates else str(weights_dir)
                    elapsed_seconds = round(time.monotonic() - train_started_monotonic, 1)
                    checkpoint_log.append({'epoch': epoch, 'epochs': epochs, 'checkpoint_path': checkpoint_path, 'elapsed_seconds': elapsed_seconds})
                    emit(
                        status='running',
                        step_index=2,
                        step_name='Model Training and Validation',
                        current_action=f'Model file updated after epoch {epoch}/{epochs}.',
                        checkpoint_saved_epoch=epoch,
                        checkpoint_path=checkpoint_path,
                        elapsed_seconds=elapsed_seconds,
                    )
                except Exception:
                    pass

            try:
                model.add_callback('on_train_batch_end', lambda trainer: _emit_training_progress(trainer, 'Training batch progress'))
                model.add_callback('on_fit_epoch_end', _epoch_callback)
                model.add_callback('on_train_epoch_end', _epoch_callback)
                model.add_callback('on_model_save', _model_save_callback)
            except Exception:
                pass

            expected_train_dir = yolo_project_dir / training_run_name
            stop_monitor = Event()
            monitor_thread = _start_yolo_artifact_monitor(
                expected_train_dir=expected_train_dir,
                epochs=int(settings.yolo_epochs),
                batch_size=batch_size,
                save_period=save_period,
                train_started_monotonic=train_started_monotonic,
                emit=emit,
                stop_event=stop_monitor,
            )
            emit(
                status='running',
                step_index=2,
                step_name='Model Training and Validation',
                current_step_percent=0,
                overall_percent=25,
                current_action=(
                    'Starting resumed YOLO training. Progress will update when epochs/checkpoints finish.'
                    if resume_checkpoint is not None else
                    'Starting YOLO training. Progress will update when epochs/checkpoints finish.'
                ),
                expected_yolo_run_dir=str(expected_train_dir),
                memory=_runtime_memory_snapshot(),
            )
            try:
                if resume_checkpoint is not None:
                    train_result = model.train(
                        resume=True,
                        project=str(yolo_project_dir),
                        name=training_run_name,
                        exist_ok=True,
                        device=device_arg,
                        workers=2,
                        save=True,
                        save_period=save_period,
                        val=True,
                        verbose=True,
                    )
                else:
                    train_result = model.train(
                        data=str(data_yaml),
                        epochs=int(settings.yolo_epochs),
                        patience=int(settings.yolo_patience),
                        imgsz=int(settings.yolo_imgsz),
                        batch=batch_size,
                        project=str(yolo_project_dir),
                        name=training_run_name,
                        exist_ok=True,
                        device=device_arg,
                        workers=2,
                        save=True,
                        save_period=save_period,
                        val=True,
                        verbose=True,
                    )
            finally:
                stop_monitor.set()
                try:
                    monitor_thread.join(timeout=2)
                except Exception:
                    pass
            train_dir = Path(getattr(train_result, 'save_dir', expected_train_dir))
            final_checkpoint = _latest_checkpoint_snapshot(train_dir / 'weights')
            emit(
                status='running',
                step_index=2,
                step_name='Model Training and Validation',
                current_step_percent=90,
                overall_percent=47.5,
                current_action=(
                    f'Training process finished. Latest checkpoint: '
                    f"{final_checkpoint.get('latest_checkpoint_name') or 'not detected yet'}. Preparing final validation."
                ),
                latest_checkpoint=final_checkpoint,
                train_dir=str(train_dir),
                memory=_runtime_memory_snapshot(),
            )
            break
        except RuntimeError as exc:
            message = str(exc)
            last_error = message
            if 'out of memory' in message.lower() or 'cuda' in message.lower() or 'mps' in message.lower():
                emit(
                    status='running',
                    step_index=2,
                    step_name='Model Training and Validation',
                    current_action=f'Batch size {batch_size} failed due memory/device error. Retrying smaller batch.',
                    error=message[:600],
                    memory=_runtime_memory_snapshot(),
                )
                if device_info.get('device_type') == 'CUDA':
                    torch.cuda.empty_cache()
                continue
            raise
        except Exception as exc:
            last_error = traceback.format_exc()
            raise

    if train_result is None or train_dir is None:
        raise RuntimeError('YOLO training failed for all batch candidates. Last error: ' + str(last_error))

    emit(
        status='running',
        step_index=2,
        step_name='Model Training and Validation',
        current_step_percent=90,
        overall_percent=47.5,
        current_action='Training completed. Running final validation metrics.',
        batch_size=selected_batch,
        train_dir=str(train_dir),
    )

    run.status = 'model_validation_running'
    db.commit()

    emit(
        status='running',
        step_index=2,
        step_name='Model Training and Validation',
        current_step_percent=92,
        overall_percent=48,
        current_action=f"Loading best.pt for final validation: {train_dir / 'weights' / 'best.pt'}",
        memory=_runtime_memory_snapshot(),
    )
    model = YOLO(str(train_dir / 'weights' / 'best.pt'))
    emit(
        status='running',
        step_index=2,
        step_name='Model Training and Validation',
        current_step_percent=95,
        overall_percent=48.75,
        current_action='Running final YOLO validation with configured confidence and IoU thresholds.',
        memory=_runtime_memory_snapshot(),
    )
    metrics = model.val(
        data=str(data_yaml),
        imgsz=int(settings.yolo_imgsz),
        batch=max(1, int(selected_batch or 1)),
        project=str(yolo_project_dir),
        name=f'{training_run_name}_val',
        exist_ok=True,
        device=device_arg,
        conf=float(settings.yolo_conf_threshold),
        iou=float(settings.yolo_iou_threshold),
        verbose=True,
    )

    emit(
        status='running',
        step_index=2,
        step_name='Model Training and Validation',
        current_step_percent=100,
        overall_percent=50,
        current_action='Model training and validation completed.',
    )

    emit(
        status='running',
        step_index=3,
        step_name='Producing Metrics',
        current_step_percent=25,
        overall_percent=56.25,
        current_action='Extracting validation metrics, class confidence scores, and artifacts.',
    )

    run.status = 'metrics_running'
    db.commit()

    metric_payload = _build_metric_payload(metrics, class_mapping_rows)
    global_metrics = metric_payload.get('global', {})
    per_class = metric_payload.get('per_class', [])

    artifacts: list[dict[str, str]] = []
    artifacts.append({'artifact_type': 'yolo_workspace', 'artifact_path': str(train_dir)})
    # Copy model weights and common YOLO artifacts.
    _copy_if_exists(train_dir / 'weights' / 'best.pt', model_dir / 'best.pt', artifacts, 'model_best')
    _copy_if_exists(train_dir / 'weights' / 'last.pt', model_dir / 'last.pt', artifacts, 'model_last')
    _copy_if_exists(train_dir / 'weights' / 'best.pt', latest_model_dir / 'best.pt', artifacts, 'latest_model_best')
    _copy_if_exists(train_dir / 'weights' / 'last.pt', latest_model_dir / 'last.pt', artifacts, 'latest_model_last')
    for name in ['results.csv', 'args.yaml', 'confusion_matrix.png', 'confusion_matrix_normalized.png', 'PR_curve.png', 'P_curve.png', 'R_curve.png', 'F1_curve.png', 'labels.jpg', 'labels_correlogram.jpg']:
        _copy_if_exists(train_dir / name, training_dir / name, artifacts, 'training_artifact')
    # Copy selected validation/prediction preview images only.
    for img_path in sorted(train_dir.glob('val_batch*.jpg'))[:6] + sorted(train_dir.glob('train_batch*.jpg'))[:6]:
        _copy_if_exists(img_path, training_dir / img_path.name, artifacts, 'training_preview')

    # Copy generation documentation into training run folder for write-up continuity.
    docs_dir = Path(dataset_summary.get('documentation_dir') or dataset_summary.get('latest_dir') or '')
    if docs_dir.exists():
        for name in ['generation_summary.json', 'generation_log.csv', 'item_appearance_summary.csv', 'background_usage_summary.csv', 'class_mapping.csv', 'data.yaml', 'sample_preview_grid.png']:
            _copy_if_exists(docs_dir / name, training_dir / name, artifacts, 'dataset_documentation')
        _copy_dir_if_exists(docs_dir / 'writeup_samples', training_dir / 'writeup_samples', artifacts, 'writeup_samples')

    # Save configs and metrics.
    final_summary = {
        'workflow_release': 'v0',
        'training_run_id': training_run_id,
        'status': 'model_trained',
        'model_name': settings.yolo_model_name,
        'selected_batch_size': selected_batch,
        'requested_batch_size': int(requested_batch_size or settings.yolo_batch_size),
        'batch_cap': settings.yolo_batch_cap,
        'cpu_batch_size': settings.yolo_cpu_batch_size,
        'save_period_epochs': settings.yolo_save_period,
        'resume_checkpoint_path': str(resume_checkpoint) if resume_checkpoint is not None else None,
        'dataset_cache_dir': dataset_summary.get('dataset_cache_dir'),
        'training_data_yaml': str(data_yaml),
        'epochs_cap': settings.yolo_epochs,
        'patience': settings.yolo_patience,
        'device': device_info,
        'dataset': dataset_summary,
        'global_metrics': global_metrics,
        'per_class_metrics': per_class,
        'inference_settings': {
            'confidence_threshold': settings.yolo_conf_threshold,
            'iou_threshold': settings.yolo_iou_threshold,
            'stable_detection_seconds': settings.yolo_stable_detection_seconds,
        },
        'runtime_train_dir': str(train_dir),
        'model_dir': str(model_dir),
        'latest_model_dir': str(latest_model_dir),
        'training_dir': str(training_dir),
        'artifacts': artifacts,
        'memory_final': _runtime_memory_snapshot(),
        'elapsed_seconds': round(time.monotonic() - train_started_monotonic, 1),
        'checkpoint_save_period_epochs': save_period,
        'checkpoint_events_observed': checkpoint_log,
        'resume_policy': 'Use last.pt/best.pt saved by YOLO when available. Extra every-N epoch checkpoint files are disabled by default to reduce storage.',
    }
    (training_dir / 'final_metrics.json').write_text(json.dumps(_json_safe(final_summary), indent=2), encoding='utf-8')
    (model_dir / 'model_config.json').write_text(json.dumps(_json_safe(training_config), indent=2), encoding='utf-8')
    (latest_model_dir / 'model_config.json').write_text(json.dumps(_json_safe(training_config), indent=2), encoding='utf-8')

    if epoch_log:
        with (training_dir / 'training_epoch_memory_log.csv').open('w', newline='', encoding='utf-8') as f:
            keys = sorted(set().union(*(row.keys() for row in epoch_log)))
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(epoch_log)
        artifacts.append({'artifact_type': 'training_memory_log', 'artifact_path': str(training_dir / 'training_epoch_memory_log.csv')})
    if checkpoint_log:
        with (training_dir / 'checkpoint_save_log.csv').open('w', newline='', encoding='utf-8') as f:
            keys = sorted(set().union(*(row.keys() for row in checkpoint_log)))
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(checkpoint_log)
        artifacts.append({'artifact_type': 'checkpoint_save_log', 'artifact_path': str(training_dir / 'checkpoint_save_log.csv')})

    # Re-save final metrics after late-created log artifacts are appended.
    final_summary['artifacts'] = artifacts
    (training_dir / 'final_metrics.json').write_text(json.dumps(_json_safe(final_summary), indent=2), encoding='utf-8')

    emit(
        status='running',
        step_index=3,
        step_name='Producing Metrics',
        current_step_percent=100,
        overall_percent=75,
        current_action='Metrics, training logs, and confidence scores prepared. Saving model records.',
    )

    emit(
        status='running',
        step_index=4,
        step_name='Saving Model',
        current_step_percent=20,
        overall_percent=80,
        current_action='Saving model metadata and database records.',
    )

    run.status = 'saving_model_running'
    db.commit()

    # Persist model state and per-class metrics.
    db.execute(text("UPDATE model_versions SET status='inactive' WHERE status='active'"))
    model_version = ModelVersion(
        model_name=settings.yolo_model_name,
        model_path=str(latest_model_dir / 'best.pt'),
        status='active',
        global_map50=global_metrics.get('map50'),
        global_map5095=global_metrics.get('map5095'),
        precision_score=global_metrics.get('precision'),
        recall_score=global_metrics.get('recall'),
        training_run_id=training_run_id,
    )
    db.add(model_version)

    for artifact in artifacts:
        db.add(ModelTrainingArtifact(training_run_id=training_run_id, artifact_type=artifact['artifact_type'], artifact_path=artifact['artifact_path']))

    for row in per_class:
        db.add(ModelClassMetric(
            training_run_id=training_run_id,
            item_id=row.get('item_id'),
            class_id=row.get('class_id'),
            class_name=row.get('class_name'),
            precision_score=row.get('precision'),
            recall_score=row.get('recall'),
            map50=row.get('map50'),
            map5095=row.get('map5095'),
            confidence_score=row.get('confidence_score'),
        ))
        item = db.query(Item).filter(Item.item_id == row.get('item_id')).first()
        if item is not None:
            item.item_confidence = float(row.get('confidence_score') or 0.0)
            item.model_status = 'trained'

    save_inference_settings(db)
    run.status = 'model_trained'
    run.completed_at = datetime.now()
    run.metrics_json = json.dumps(_json_safe(final_summary))
    db.commit()

    health_log(db, 'info', f"YOLOv8n model trained and saved: {latest_model_dir / 'best.pt'}")
    if actor is not None:
        action_log(db, actor, 'TRAIN_YOLO_MODEL', 'training_runs', training_run_id, new_values=final_summary)

    if settings.yolo_delete_runtime_dataset_after_success:
        try:
            emit(
                status='running',
                step_index=4,
                step_name='Saving Model',
                current_step_percent=90,
                overall_percent=97.5,
                current_action=f'Deleting temporary runtime synthetic dataset after successful training: {runtime_dataset_root}',
            )
            if runtime_dataset_root.exists():
                shutil.rmtree(runtime_dataset_root)
            final_summary['runtime_dataset_deleted_after_success'] = True
            cache_removed = False
            if not settings.synthetic_keep_dataset_cache_after_success:
                for cache_key in ['dataset_cache_dir', 'background_cache_dir']:
                    cache_path = dataset_summary.get(cache_key)
                    if cache_path and Path(cache_path).exists():
                        shutil.rmtree(Path(cache_path), ignore_errors=True)
                        cache_removed = True
            final_summary['dataset_cache_retained'] = bool(settings.synthetic_keep_dataset_cache_after_success)
            final_summary['completed_run_cache_removed_after_success'] = cache_removed
            emit(
                status='running',
                step_index=4,
                step_name='Saving Model',
                current_step_percent=95,
                overall_percent=98.75,
                current_action='Temporary training cache cleared after successful model saving.',
            )
        except Exception as exc:
            final_summary['runtime_dataset_delete_error'] = str(exc)
            emit(
                status='running',
                step_index=4,
                step_name='Saving Model',
                current_step_percent=95,
                overall_percent=98.75,
                current_action=f'Runtime dataset cleanup warning: {exc}',
            )

    emit(
        status='running',
        step_index=4,
        step_name='Saving Model',
        current_step_percent=100,
        overall_percent=100,
        current_action=f"Model saved: {latest_model_dir / 'best.pt'}",
        summary=final_summary,
    )
    return final_summary
