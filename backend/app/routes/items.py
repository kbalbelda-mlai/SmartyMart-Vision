from decimal import Decimal
from fastapi import APIRouter, Depends, Query, UploadFile, File, Form
from sqlalchemy.orm import Session
from typing import List, Optional
from backend.app.database import get_db
from backend.app.models import AdminUser
from backend.app.schemas import ItemRead, ItemUpdate
from backend.app.security import get_current_user
from backend.app.services.item_service import create_item_with_photos, list_items, update_item, soft_delete_item, get_item

router = APIRouter(prefix='/items', tags=['items'])

@router.post('/upload', response_model=ItemRead)
def add_item_upload(item_name: str = Form(...), item_price: Decimal = Form(...), ref_photo1: UploadFile = File(...), ref_photo2: UploadFile = File(...), ref_photo3: UploadFile = File(...), db: Session = Depends(get_db), actor: AdminUser = Depends(get_current_user)):
    return create_item_with_photos(db, item_name, item_price, [ref_photo1, ref_photo2, ref_photo3], actor)

@router.get('', response_model=List[ItemRead])
def get_items(include_deleted: bool = Query(False), db: Session = Depends(get_db), actor: AdminUser = Depends(get_current_user)):
    return list_items(db, include_deleted)

@router.get('/{item_id}', response_model=ItemRead)
def get_item_detail(item_id: int, db: Session = Depends(get_db), actor: AdminUser = Depends(get_current_user)):
    return get_item(db, item_id)

@router.patch('/{item_id}', response_model=ItemRead)
def edit_item(item_id: int, item_name: Optional[str] = Form(None), item_price: Optional[Decimal] = Form(None), ref_photo1: Optional[UploadFile] = File(None), ref_photo2: Optional[UploadFile] = File(None), ref_photo3: Optional[UploadFile] = File(None), db: Session = Depends(get_db), actor: AdminUser = Depends(get_current_user)):
    payload = ItemUpdate(item_name=item_name, item_price=item_price)
    photos = [p for p in [ref_photo1, ref_photo2, ref_photo3] if p is not None]
    return update_item(db, item_id, payload, actor, photos if photos else None)

@router.delete('/{item_id}', response_model=ItemRead)
def delete_item(item_id: int, db: Session = Depends(get_db), actor: AdminUser = Depends(get_current_user)):
    return soft_delete_item(db, item_id, actor)
