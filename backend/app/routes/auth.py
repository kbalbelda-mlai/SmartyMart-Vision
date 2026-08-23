from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import func
from backend.app.database import get_db
from backend.app.models import AdminUser
from backend.app.schemas import LoginRequest, LoginResponse, UserRead
from backend.app.security import verify_password, create_token, get_current_user

router = APIRouter(prefix='/auth', tags=['auth'])

@router.post('/login', response_model=LoginResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    username = payload.username.strip()
    password = payload.password.strip()
    user = db.query(AdminUser).filter(func.lower(AdminUser.username) == username.lower(), AdminUser.deleted_at.is_(None), AdminUser.is_active.is_(True)).first()
    if not user or not verify_password(password, user.password_hash, user.password_salt):
        raise HTTPException(status_code=401, detail='Invalid username or password')
    token = create_token(user.user_id, user.username, user.role)
    return {'token': token, 'username': user.username, 'role': user.role, 'user_id': user.user_id}

@router.get('/me', response_model=UserRead)
def me(current_user: AdminUser = Depends(get_current_user)):
    return current_user
