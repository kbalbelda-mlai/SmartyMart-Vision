from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.app.database import get_db
from backend.app.schemas import InferenceFrameRequest, InferenceFrameResponse, InferenceSettingsUpdate
from backend.app.services.inference_service import detect_frame, inference_status, update_inference_settings

router = APIRouter(prefix='/inference', tags=['inference'])

@router.get('/status')
def get_inference_status(db: Session = Depends(get_db)):
    return inference_status(db)


@router.get('/settings')
def get_inference_settings(db: Session = Depends(get_db)):
    return inference_status(db)

@router.patch('/settings')
def patch_inference_settings(payload: InferenceSettingsUpdate, db: Session = Depends(get_db)):
    try:
        return update_inference_settings(db, payload.model_dump(exclude_none=True))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

@router.post('/detect', response_model=InferenceFrameResponse)
def detect(payload: InferenceFrameRequest, db: Session = Depends(get_db)):
    return detect_frame(db, payload.image_data, payload.confidence_threshold, payload.iou_threshold)
