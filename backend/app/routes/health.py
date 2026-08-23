from fastapi import APIRouter
from backend.app.config import settings
from backend.app.services.model_update_job_service import get_runtime_info

router = APIRouter(prefix='/health', tags=['health'])


@router.get('')
def health_check():
    return {'status': 'ok', 'app_name': settings.app_name, 'app_version': settings.app_version}


@router.get('/runtime-info')
def runtime_info():
    return get_runtime_info()
