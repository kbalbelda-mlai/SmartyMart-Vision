from pathlib import Path
import os
from pydantic import BaseModel


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env_bool(name: str, default: str = 'false') -> bool:
    return os.getenv(name, default).strip().lower() in {'1', 'true', 'yes', 'y', 'on'}


def _env_int(name: str, default: str) -> int:
    try:
        return int(os.getenv(name, default))
    except Exception:
        return int(default)


class Settings(BaseModel):
    app_name: str = 'SmartyMart-Vision API'
    app_version: str = 'v0'
    project_root: Path = PROJECT_ROOT
    database_url: str = os.getenv('SMARTYMART_DATABASE_URL', f"sqlite:///{PROJECT_ROOT / 'database' / 'smartymart.db'}")
    default_admin_username: str = os.getenv('SMARTYMART_DEFAULT_ADMIN_USERNAME', 'Admin')
    default_admin_password: str = os.getenv('SMARTYMART_DEFAULT_ADMIN_PASSWORD', 'ChangeMe123!')
    secret_key: str = os.getenv('SMARTYMART_SECRET_KEY', 'dev-secret-change-me')
    cors_origins: list[str] = ['http://localhost:5173', 'http://127.0.0.1:5173']
    cors_origin_regex: str | None = os.getenv('SMARTYMART_CORS_ORIGIN_REGEX', r'https://.*')

    # Persistent project data stored in the project workspace.
    item_ref_dir: Path = Path('data/item_refs')
    background_dir: Path = Path('data/backgrounds')
    synthetic_temp_dir: Path = Path('data/synthetic_temp')

    # Heavy generated files use an ignored runtime workspace by default.
    synthetic_runtime_root: Path = Path(os.getenv('SMARTYMART_SYNTHETIC_RUNTIME_ROOT', str(PROJECT_ROOT / '.runtime' / 'synthetic')))
    synthetic_images_per_item: int = _env_int('SMARTYMART_SYNTHETIC_IMAGES_PER_ITEM', '300')
    synthetic_image_size: int = _env_int('SMARTYMART_SYNTHETIC_IMAGE_SIZE', '640')
    synthetic_keep_after_generation: bool = _env_bool('SMARTYMART_SYNTHETIC_KEEP_AFTER_GENERATION', 'true')
    synthetic_allow_auto_backgrounds: bool = _env_bool('SMARTYMART_ALLOW_AUTO_BACKGROUNDS', 'false')
    synthetic_copy_full_dataset_to_workspace: bool = _env_bool('SMARTYMART_SYNTHETIC_COPY_FULL_DATASET_TO_WORKSPACE', os.getenv('SMARTYMART_SYNTHETIC_COPY_FULL_DATASET_TO_DRIVE', 'false'))
    synthetic_dataset_cache_dir: Path = Path(os.getenv('SMARTYMART_SYNTHETIC_DATASET_CACHE_DIR', 'training_runs/_dataset_cache'))
    background_cache_dir: Path = Path(os.getenv('SMARTYMART_BACKGROUND_CACHE_DIR', 'training_runs/_background_cache'))
    synthetic_keep_dataset_cache_after_success: bool = _env_bool('SMARTYMART_KEEP_DATASET_CACHE_AFTER_SUCCESS', 'false')
    synthetic_parallel_mode: str = os.getenv('SMARTYMART_SYNTHETIC_PARALLEL_MODE', 'auto')
    synthetic_parallel_workers: int = _env_int('SMARTYMART_SYNTHETIC_PARALLEL_WORKERS', '4')

    # Single standard YOLO configuration. No hyperparameter tuning.
    yolo_model_name: str = os.getenv('SMARTYMART_YOLO_MODEL_NAME', 'yolov8n.pt')
    yolo_epochs: int = _env_int('SMARTYMART_YOLO_EPOCHS', '300')
    yolo_patience: int = _env_int('SMARTYMART_YOLO_PATIENCE', '50')
    yolo_batch_size: int = _env_int('SMARTYMART_YOLO_BATCH_SIZE', '512')
    yolo_batch_cap: int = _env_int('SMARTYMART_YOLO_BATCH_CAP', '2048')
    yolo_cpu_batch_size: int = _env_int('SMARTYMART_YOLO_CPU_BATCH_SIZE', '1')
    yolo_save_period: int = _env_int('SMARTYMART_YOLO_SAVE_PERIOD', '-1')
    yolo_imgsz: int = _env_int('SMARTYMART_YOLO_IMGSZ', '640')
    yolo_conf_threshold: float = float(os.getenv('SMARTYMART_YOLO_CONF_THRESHOLD', '0.40'))
    yolo_iou_threshold: float = float(os.getenv('SMARTYMART_YOLO_IOU_THRESHOLD', '0.45'))
    yolo_stable_detection_seconds: float = float(os.getenv('SMARTYMART_STABLE_DETECTION_SECONDS', '1.0'))
    yolo_project_dir: Path = Path(os.getenv('SMARTYMART_YOLO_PROJECT_DIR', str(PROJECT_ROOT / '.runtime' / 'yolo_runs')))
    model_artifact_dir: Path = Path(os.getenv('SMARTYMART_MODEL_ARTIFACT_DIR', 'models'))
    training_artifact_dir: Path = Path(os.getenv('SMARTYMART_TRAINING_ARTIFACT_DIR', 'training_runs'))
    yolo_delete_runtime_dataset_after_success: bool = _env_bool('SMARTYMART_DELETE_RUNTIME_DATASET_AFTER_SUCCESS', 'true')

    # UI/progress logging during long YOLO calls.
    # last.pt/best.pt are maintained by YOLO; these settings only control
    # lightweight heartbeat/status messages so the frontend does not look frozen.
    yolo_training_alive_log_seconds: int = _env_int('SMARTYMART_YOLO_TRAINING_ALIVE_LOG_SECONDS', '30')
    yolo_training_progress_log_seconds: int = _env_int('SMARTYMART_YOLO_TRAINING_PROGRESS_LOG_SECONDS', '15')

    # Runtime job heartbeat / stalled-job detection.
    job_heartbeat_interval_seconds: int = _env_int('SMARTYMART_JOB_HEARTBEAT_INTERVAL_SECONDS', '10')
    job_heartbeat_warning_seconds: int = _env_int('SMARTYMART_JOB_HEARTBEAT_WARNING_SECONDS', '60')
    job_heartbeat_timeout_seconds: int = _env_int('SMARTYMART_JOB_HEARTBEAT_TIMEOUT_SECONDS', '300')


settings = Settings()



def ensure_project_directories() -> None:
    """Create runtime folders on demand so the repository does not need empty placeholders."""
    folders = [
        settings.project_root / 'database',
        settings.project_root / settings.item_ref_dir,
        settings.project_root / settings.background_dir / 'solid_colors',
        settings.project_root / settings.background_dir / 'patterns',
        settings.project_root / settings.background_dir / 'real_life',
        settings.project_root / settings.synthetic_temp_dir,
        settings.project_root / settings.model_artifact_dir,
        settings.project_root / settings.training_artifact_dir,
        settings.project_root / 'reports',
        settings.project_root / 'runtime_logs',
        settings.project_root / 'test_inference_inputs',
        settings.synthetic_runtime_root,
        settings.yolo_project_dir,
    ]
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
