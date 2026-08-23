from pathlib import Path
import shutil

from sqlalchemy import create_engine, text, func
from sqlalchemy.engine.url import make_url
from sqlalchemy.orm import sessionmaker, declarative_base
from backend.app.config import settings, ensure_project_directories

connect_args = {}
if settings.database_url.startswith('sqlite'):
    connect_args = {'check_same_thread': False}

engine = create_engine(settings.database_url, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _sqlite_database_path() -> Path | None:
    try:
        url = make_url(settings.database_url)
    except Exception:
        return None
    if not str(url.drivername).startswith('sqlite') or not url.database:
        return None
    path = Path(url.database)
    if not path.is_absolute():
        path = settings.project_root / path
    return path


def _prepare_database_file() -> None:
    db_path = _sqlite_database_path()
    if db_path is None:
        return
    db_path.parent.mkdir(parents=True, exist_ok=True)
    demo_db = db_path.parent / 'demo_smartymart.db'
    if not db_path.exists() and demo_db.exists():
        shutil.copy2(demo_db, db_path)


def initialize_database():
    ensure_project_directories()
    _prepare_database_file()
    from backend.app import models  # noqa
    Base.metadata.create_all(bind=engine)
    create_sql_features()
    seed_default_admin()
    seed_inference_settings()
    mark_interrupted_training_runs()


def _safe_exec(conn, sql: str) -> None:
    try:
        conn.execute(text(sql))
    except Exception:
        # Existing SQLite databases may already have partial schema state.
        # This keeps initialization tolerant across local demo runs.
        pass


def create_sql_features():
    with engine.begin() as conn:
        conn.execute(text('CREATE UNIQUE INDEX IF NOT EXISTS unique_active_item_name ON items (lower(item_name)) WHERE deleted_at IS NULL;'))
        conn.execute(text('CREATE UNIQUE INDEX IF NOT EXISTS unique_active_username ON admin_users (lower(username)) WHERE deleted_at IS NULL;'))
        conn.execute(text('CREATE UNIQUE INDEX IF NOT EXISTS unique_username_all_status ON admin_users (lower(username));'))
        _safe_exec(conn, 'CREATE INDEX IF NOT EXISTS idx_dataset_generation_training_run ON dataset_generation_runs(training_run_id);')
        _safe_exec(conn, 'CREATE INDEX IF NOT EXISTS idx_item_appearance_training_run ON dataset_item_appearance_summary(training_run_id);')
        _safe_exec(conn, 'CREATE INDEX IF NOT EXISTS idx_background_usage_training_run ON dataset_background_usage_summary(training_run_id);')
        _safe_exec(conn, 'CREATE INDEX IF NOT EXISTS idx_class_metrics_training_run ON model_class_metrics(training_run_id);')
        _safe_exec(conn, 'CREATE INDEX IF NOT EXISTS idx_training_artifacts_training_run ON model_training_artifacts(training_run_id);')
        _safe_exec(conn, 'ALTER TABLE model_versions ADD COLUMN global_map5095 FLOAT;')
        _safe_exec(conn, 'ALTER TABLE model_versions ADD COLUMN precision_score FLOAT;')
        _safe_exec(conn, 'ALTER TABLE model_versions ADD COLUMN recall_score FLOAT;')
        _safe_exec(conn, 'ALTER TABLE model_versions ADD COLUMN training_run_id INTEGER;')
        _safe_exec(conn, 'ALTER TABLE transactions ADD COLUMN cashier_user_id INTEGER;')
        _safe_exec(conn, 'ALTER TABLE transactions ADD COLUMN cashier_username_snapshot VARCHAR(255);')

        conn.execute(text('DROP VIEW IF EXISTS active_item_roster;'))
        conn.execute(text("""CREATE VIEW active_item_roster AS SELECT item_id, item_name, item_price, item_confidence, model_status, created_at, updated_at FROM items WHERE deleted_at IS NULL;"""))
        conn.execute(text('DROP VIEW IF EXISTS daily_sales_summary;'))
        conn.execute(text("""CREATE VIEW daily_sales_summary AS SELECT DATE(transaction_datetime) AS sales_date, COUNT(transaction_id) AS total_transactions, COALESCE(SUM(total_amount),0) AS total_sales, COALESCE(SUM(total_item_count),0) AS total_items_sold FROM transactions GROUP BY DATE(transaction_datetime) ORDER BY sales_date DESC;"""))
        conn.execute(text('DROP VIEW IF EXISTS item_sales_summary;'))
        conn.execute(text("""CREATE VIEW item_sales_summary AS SELECT LOWER(item_name_snapshot) AS item_name_key, item_name_snapshot AS item_name_display, SUM(quantity) AS total_quantity_sold, SUM(line_total) AS total_revenue, COUNT(DISTINCT transaction_id) AS transaction_count FROM transaction_items GROUP BY LOWER(item_name_snapshot), item_name_snapshot ORDER BY total_revenue DESC;"""))
        conn.execute(text('DROP VIEW IF EXISTS model_health_summary;'))
        conn.execute(text("""CREATE VIEW model_health_summary AS SELECT severity, COUNT(*) AS log_count, MAX(created_at) AS latest_log_at FROM model_health_logs WHERE resolved_at IS NULL GROUP BY severity ORDER BY latest_log_at DESC;"""))
        conn.execute(text('DROP VIEW IF EXISTS latest_training_summary;'))
        conn.execute(text("""CREATE VIEW latest_training_summary AS SELECT training_run_id, status, started_at, completed_at, notes FROM training_runs ORDER BY training_run_id DESC LIMIT 10;"""))



def mark_interrupted_training_runs():
    """Mark persisted training runs as interrupted when a new runtime starts.

    In-memory frontend jobs disappear when the runtime is replaced, so stale
    running states should not look like they are still active forever.
    """
    from backend.app.models import TrainingRun
    db = SessionLocal()
    try:
        interrupted_statuses = {
            'synthetic_generation_running',
            'model_training_running',
            'model_validation_running',
            'metrics_running',
            'saving_model_running',
        }
        rows = db.query(TrainingRun).filter(TrainingRun.status.in_(interrupted_statuses)).all()
        for row in rows:
            row.status = 'interrupted_runtime_restart'
            note = row.notes or ''
            marker = 'Marked interrupted because the backend runtime restarted before completion.'
            row.notes = (note + '\n' + marker).strip() if marker not in note else note
        db.commit()
    finally:
        db.close()

def seed_default_admin():
    """Create or refresh the default dev owner account from environment variables."""
    from backend.app.models import AdminUser
    from backend.app.security import hash_password
    from backend.app.config import settings, ensure_project_directories
    db = SessionLocal()
    try:
        username = settings.default_admin_username
        password_hash, salt = hash_password(settings.default_admin_password)
        existing = db.query(AdminUser).filter(func.lower(AdminUser.username) == username.lower(), AdminUser.deleted_at.is_(None)).first()
        if existing:
            existing.password_hash = password_hash
            existing.password_salt = salt
            existing.role = 'owner'
            existing.is_active = True
            db.commit()
            return
        user = AdminUser(username=username, password_hash=password_hash, password_salt=salt, role='owner', is_active=True)
        db.add(user)
        db.commit()
    finally:
        db.close()


def seed_inference_settings():
    from backend.app.models import InferenceSetting
    from backend.app.config import settings, ensure_project_directories
    defaults = {
        'confidence_threshold': str(settings.yolo_conf_threshold),
        'iou_threshold': str(settings.yolo_iou_threshold),
        'stable_detection_seconds': str(settings.yolo_stable_detection_seconds),
        'active_model_name': settings.yolo_model_name,
    }
    db = SessionLocal()
    try:
        for key, value in defaults.items():
            row = db.query(InferenceSetting).filter(InferenceSetting.setting_key == key).first()
            if row is None:
                db.add(InferenceSetting(setting_key=key, setting_value=value))
        db.commit()
    finally:
        db.close()
