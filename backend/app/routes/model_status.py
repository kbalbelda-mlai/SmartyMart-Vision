from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session
from sqlalchemy import text

from backend.app.database import get_db
from backend.app.models import ModelHealthLog, AdminActionLog, TrainingRun, ModelVersion, ModelTrainingArtifact
from backend.app.security import get_current_user
from backend.app.services.log_service import health_log
from backend.app.services.model_update_job_service import (
    create_job,
    get_active_job,
    get_job,
    get_update_estimate,
    start_model_update_job,
    get_resumable_training_runs,
    create_resume_job,
    start_resume_training_job,
)

router = APIRouter(prefix='/model-status', tags=['model-status'])


class ModelUpdateRequest(BaseModel):
    requested_batch_size: int | None = None



@router.get('/health-logs')
def health_logs(db: Session = Depends(get_db), user=Depends(get_current_user)):
    rows = db.query(ModelHealthLog).order_by(ModelHealthLog.log_id.desc()).all()
    return [{'log_id': r.log_id, 'severity': r.severity, 'message': r.message, 'related_item_id': r.related_item_id, 'created_at': r.created_at, 'resolved_at': r.resolved_at} for r in rows]


@router.get('/action-logs')
def action_logs(db: Session = Depends(get_db), user=Depends(get_current_user)):
    rows = db.query(AdminActionLog).order_by(AdminActionLog.action_id.desc()).limit(100).all()
    return [{'action_id': r.action_id, 'actor_username': r.actor_username, 'action_type': r.action_type, 'target_table': r.target_table, 'target_id': r.target_id, 'created_at': r.created_at} for r in rows]


@router.get('/update-summary')
def update_summary(db: Session = Depends(get_db), user=Depends(get_current_user)):
    items = db.execute(text("""
        SELECT item_id, item_name, item_confidence, model_status, deleted_at,
        CASE
            WHEN deleted_at IS NOT NULL THEN 'DELETED'
            WHEN model_status = 'pending_training' THEN 'NEW'
            WHEN model_status = 'needs_update' THEN 'FOR RETRAINING'
            ELSE 'RETAINED'
        END AS update_status
        FROM items
        ORDER BY item_id
    """)).fetchall()
    return [dict(r._mapping) for r in items]


@router.get('/training-runs')
def training_runs(limit: int = 10, db: Session = Depends(get_db), user=Depends(get_current_user)):
    rows = db.query(TrainingRun).order_by(TrainingRun.training_run_id.desc()).limit(max(1, min(50, int(limit)))).all()
    result = []
    for r in rows:
        artifacts = db.query(ModelTrainingArtifact).filter(ModelTrainingArtifact.training_run_id == r.training_run_id).all()
        active_model = db.query(ModelVersion).filter(ModelVersion.training_run_id == r.training_run_id).first()
        result.append({
            'training_run_id': r.training_run_id,
            'status': r.status,
            'started_at': r.started_at,
            'completed_at': r.completed_at,
            'notes': r.notes,
            'has_active_model': bool(active_model and active_model.status == 'active'),
            'artifact_count': len(artifacts),
            'artifact_paths': [a.artifact_path for a in artifacts[:8]],
        })
    return result


@router.get('/resumable-training')
def resumable_training(db: Session = Depends(get_db), user=Depends(get_current_user)):
    return get_resumable_training_runs(db)


@router.post('/resume-training/{training_run_id}')
def resume_training(training_run_id: int, db: Session = Depends(get_db), user=Depends(get_current_user)):
    active_job = get_active_job()
    if active_job:
        return {
            'status': 'already_running',
            'message': 'A model update or resume job is already running. Reusing the current job progress screen.',
            'job_id': active_job['job_id'],
            'job': active_job,
        }
    resumable = get_resumable_training_runs(db, limit=20)
    match = next((r for r in resumable.get('resumable_runs', []) if int(r.get('training_run_id')) == int(training_run_id)), None)
    if not match or not match.get('can_resume'):
        raise HTTPException(status_code=400, detail='This training run cannot be resumed because a checkpoint or cached dataset is missing.')
    job = create_resume_job(getattr(user, 'user_id', None), int(training_run_id))
    start_resume_training_job(job['job_id'], getattr(user, 'user_id', None), int(training_run_id))
    return {
        'status': 'started',
        'message': f'Resuming training run {training_run_id} from the latest saved checkpoint.',
        'job_id': job['job_id'],
        'job': job,
    }


@router.get('/update-jobs/active')
def active_update_job(db: Session = Depends(get_db), user=Depends(get_current_user)):
    active_job = get_active_job()
    return {'active_job': active_job}


@router.get('/update-estimate')
def update_estimate(db: Session = Depends(get_db), user=Depends(get_current_user)):
    return get_update_estimate(db)


@router.post('/update-request')
def update_request(payload: ModelUpdateRequest | None = None, db: Session = Depends(get_db), user=Depends(get_current_user)):
    active_job = get_active_job()
    if active_job:
        return {
            'status': 'already_running',
            'message': 'A model update job is already running. Reusing the current job progress screen.',
            'job_id': active_job['job_id'],
            'job': active_job,
        }

    requested_batch_size = None
    if payload is not None and payload.requested_batch_size is not None:
        requested_batch_size = max(1, int(payload.requested_batch_size))
    job = create_job(getattr(user, 'user_id', None), requested_batch_size=requested_batch_size)
    start_model_update_job(job['job_id'], getattr(user, 'user_id', None))
    return {
        'status': 'started',
        'message': 'Model update started: synthetic generation, the workspace dataset cache, YOLOv8n training/validation, metrics, and model saving.',
        'job_id': job['job_id'],
        'job': job,
    }


@router.get('/update-jobs/{job_id}')
def update_job_status(job_id: str, db: Session = Depends(get_db), user=Depends(get_current_user)):
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail='Model update job not found in this runtime session.')
    return job


@router.get('/synthetic-latest')
def synthetic_latest(db: Session = Depends(get_db), user=Depends(get_current_user)):
    from pathlib import Path
    import json
    from backend.app.config import settings

    latest_summary = settings.project_root / settings.synthetic_temp_dir / 'latest_run' / 'generation_summary.json'
    if not latest_summary.exists():
        return {'status': 'not_found', 'message': 'No synthetic dataset documentation has been generated yet.'}
    return json.loads(latest_summary.read_text(encoding='utf-8'))
