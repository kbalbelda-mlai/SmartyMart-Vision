import json
from sqlalchemy.orm import Session
from backend.app.models import AdminActionLog, ModelHealthLog, AdminUser


def action_log(db: Session, actor: AdminUser | None, action_type: str, target_table: str, target_id=None, old_values=None, new_values=None):
    row = AdminActionLog(
        actor_user_id=actor.user_id if actor else None,
        actor_username=actor.username if actor else 'system',
        action_type=action_type,
        target_table=target_table,
        target_id=str(target_id) if target_id is not None else None,
        old_values_json=json.dumps(old_values, default=str) if old_values is not None else None,
        new_values_json=json.dumps(new_values, default=str) if new_values is not None else None,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def health_log(db: Session, severity: str, message: str, related_item_id: int | None = None):
    row = ModelHealthLog(severity=severity, message=message, related_item_id=related_item_id)
    db.add(row)
    db.commit()
    db.refresh(row)
    return row
