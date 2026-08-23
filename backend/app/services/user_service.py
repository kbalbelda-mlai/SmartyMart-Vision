from sqlalchemy.orm import Session
from sqlalchemy import func
from fastapi import HTTPException
from backend.app.models import AdminUser
from backend.app.schemas import UserCreate, UserUpdate
from backend.app.security import hash_password
from backend.app.services.log_service import action_log


def user_by_username_any_status(db: Session, username: str, exclude_user_id=None):
    q = db.query(AdminUser).filter(func.lower(AdminUser.username) == username.lower())
    if exclude_user_id:
        q = q.filter(AdminUser.user_id != exclude_user_id)
    return q.first()


def active_user_by_username(db: Session, username: str, exclude_user_id=None):
    q = db.query(AdminUser).filter(func.lower(AdminUser.username) == username.lower(), AdminUser.deleted_at.is_(None))
    if exclude_user_id:
        q = q.filter(AdminUser.user_id != exclude_user_id)
    return q.first()


def create_user(db: Session, payload: UserCreate, actor: AdminUser):
    username = payload.username.strip()
    if username.lower() == 'admin':
        raise HTTPException(status_code=409, detail='The hard-coded Admin account already exists and cannot be duplicated.')
    if user_by_username_any_status(db, username):
        raise HTTPException(status_code=409, detail='Username already exists. Usernames are compared case-insensitively and cannot be reused.')
    password_hash, salt = hash_password(payload.password)
    user = AdminUser(username=username, password_hash=password_hash, password_salt=salt, role='admin', is_active=True)
    db.add(user); db.commit(); db.refresh(user)
    action_log(db, actor, 'CREATE_USER', 'admin_users', user.user_id, new_values={'username': user.username, 'role': user.role})
    return user


def list_users(db: Session, include_deleted=False):
    q = db.query(AdminUser)
    if not include_deleted:
        q = q.filter(AdminUser.deleted_at.is_(None))
    return q.order_by(ItemOrderKey(AdminUser.username), AdminUser.user_id).all()


def ItemOrderKey(column):
    # Keep the hard-coded Admin account visually near the top, then sort the rest alphabetically.
    return func.lower(column)


def update_user(db: Session, user_id: int, payload: UserUpdate, actor: AdminUser):
    user = db.query(AdminUser).filter(AdminUser.user_id == user_id).first()
    if not user: raise HTTPException(status_code=404, detail='User not found')
    if user.deleted_at is not None: raise HTTPException(status_code=400, detail='Cannot edit soft-deleted user')
    old = {'username': user.username, 'role': user.role, 'is_active': user.is_active}
    data = payload.model_dump(exclude_unset=True)

    # Admin management.6 UI only permits password changes. Username/role editing is intentionally ignored server-side.
    if 'password' in data and data['password']:
        user.password_hash, user.password_salt = hash_password(data['password'])

    if 'is_active' in data and data['is_active'] is not None and user.username.lower() != 'admin':
        user.is_active = data['is_active']

    db.commit(); db.refresh(user)
    action_log(db, actor, 'CHANGE_USER_PASSWORD', 'admin_users', user.user_id, old_values=old, new_values={'username': user.username, 'role': user.role, 'is_active': user.is_active})
    return user


def soft_delete_user(db: Session, user_id: int, actor: AdminUser):
    user = db.query(AdminUser).filter(AdminUser.user_id == user_id).first()
    if not user: raise HTTPException(status_code=404, detail='User not found')
    if user.username.lower() == 'admin':
        raise HTTPException(status_code=400, detail='The hard-coded Admin account cannot be deleted.')
    db.execute(AdminUser.__table__.update().where(AdminUser.user_id == user_id).values(is_active=False, deleted_at=func.current_timestamp()))
    db.commit()
    action_log(db, actor, 'SOFT_DELETE_USER', 'admin_users', user_id, old_values={'username': user.username, 'role': user.role})
    return db.query(AdminUser).filter(AdminUser.user_id == user_id).first()
