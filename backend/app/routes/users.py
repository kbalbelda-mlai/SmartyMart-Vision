from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from typing import List
from backend.app.database import get_db
from backend.app.models import AdminUser
from backend.app.schemas import UserCreate, UserUpdate, UserRead
from backend.app.security import require_owner
from backend.app.services.user_service import create_user, list_users, update_user, soft_delete_user

router = APIRouter(prefix='/users', tags=['users'])

@router.post('', response_model=UserRead)
def add_user(payload: UserCreate, db: Session = Depends(get_db), actor: AdminUser = Depends(require_owner)):
    return create_user(db, payload, actor)

@router.get('', response_model=List[UserRead])
def get_users(include_deleted: bool = Query(False), db: Session = Depends(get_db), actor: AdminUser = Depends(require_owner)):
    return list_users(db, include_deleted)

@router.patch('/{user_id}', response_model=UserRead)
def edit_user(user_id: int, payload: UserUpdate, db: Session = Depends(get_db), actor: AdminUser = Depends(require_owner)):
    return update_user(db, user_id, payload, actor)

@router.delete('/{user_id}', response_model=UserRead)
def delete_user(user_id: int, db: Session = Depends(get_db), actor: AdminUser = Depends(require_owner)):
    return soft_delete_user(db, user_id, actor)
