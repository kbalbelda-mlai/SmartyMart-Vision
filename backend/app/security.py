import base64, hashlib, hmac, json, os, time
from fastapi import Depends, HTTPException, Header
from sqlalchemy.orm import Session
from backend.app.config import settings
from backend.app.database import get_db
from backend.app.models import AdminUser


def hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    if salt is None:
        salt = base64.urlsafe_b64encode(os.urandom(16)).decode('utf-8')
    digest = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt.encode('utf-8'), 120000)
    return base64.urlsafe_b64encode(digest).decode('utf-8'), salt


def verify_password(password: str, password_hash: str, salt: str) -> bool:
    candidate, _ = hash_password(password, salt)
    return hmac.compare_digest(candidate, password_hash)


def _sign(payload_b64: str) -> str:
    return hmac.new(settings.secret_key.encode('utf-8'), payload_b64.encode('utf-8'), hashlib.sha256).hexdigest()


def create_token(user_id: int, username: str, role: str, expires_in_seconds: int = 8 * 3600) -> str:
    payload = {'user_id': user_id, 'username': username, 'role': role, 'exp': int(time.time()) + expires_in_seconds}
    payload_b64 = base64.urlsafe_b64encode(json.dumps(payload).encode('utf-8')).decode('utf-8')
    return f'{payload_b64}.{_sign(payload_b64)}'


def decode_token(token: str) -> dict:
    try:
        payload_b64, signature = token.split('.', 1)
        if not hmac.compare_digest(signature, _sign(payload_b64)):
            raise ValueError('Bad signature')
        payload = json.loads(base64.urlsafe_b64decode(payload_b64.encode('utf-8')).decode('utf-8'))
        if payload.get('exp', 0) < int(time.time()):
            raise ValueError('Expired token')
        return payload
    except Exception:
        raise HTTPException(status_code=401, detail='Invalid or expired token')


def get_current_user(authorization: str | None = Header(default=None), db: Session = Depends(get_db)) -> AdminUser:
    if not authorization or not authorization.startswith('Bearer '):
        raise HTTPException(status_code=401, detail='Authentication required')
    payload = decode_token(authorization.replace('Bearer ', '', 1))
    user = db.query(AdminUser).filter(AdminUser.user_id == payload['user_id'], AdminUser.deleted_at.is_(None)).first()
    if not user:
        raise HTTPException(status_code=401, detail='User not found or inactive')
    return user


def require_owner(current_user: AdminUser = Depends(get_current_user)) -> AdminUser:
    if current_user.role != 'owner':
        raise HTTPException(status_code=403, detail='Owner role required')
    return current_user
