from decimal import Decimal
from sqlalchemy.orm import Session
from sqlalchemy import func
from fastapi import HTTPException, UploadFile
from backend.app.models import Item, ItemPriceHistory, AdminUser
from backend.app.schemas import ItemUpdate
from backend.app.services.file_storage_service import save_ref_photos, delete_item_refs
from backend.app.services.log_service import action_log, health_log


def active_item_by_name(db: Session, item_name: str, exclude_item_id=None):
    q = db.query(Item).filter(func.lower(Item.item_name) == item_name.lower(), Item.deleted_at.is_(None))
    if exclude_item_id: q = q.filter(Item.item_id != exclude_item_id)
    return q.first()


def create_item_with_photos(db: Session, item_name: str, item_price: Decimal, photos: list[UploadFile], actor: AdminUser):
    if len(photos) != 3: raise HTTPException(status_code=400, detail='Exactly 3 PNG reference photos are required.')
    if active_item_by_name(db, item_name): raise HTTPException(status_code=409, detail='Active item name already exists.')
    item = Item(item_name=item_name.strip(), item_price=item_price, item_ref_photo1='pending', item_ref_photo2='pending', item_ref_photo3='pending', item_confidence=0.0, item_status='active', model_status='pending_training')
    db.add(item); db.flush()
    paths = save_ref_photos(item.item_id, photos)
    item.item_ref_photo1, item.item_ref_photo2, item.item_ref_photo3 = paths
    db.commit(); db.refresh(item)
    health_log(db, 'warning', f'New item added: {item.item_name}. Model update required before inference.', item.item_id)
    action_log(db, actor, 'CREATE_ITEM', 'items', item.item_id, new_values={'item_name': item.item_name, 'item_price': str(item.item_price), 'ref_photos': paths})
    return item


def list_items(db: Session, include_deleted=False):
    q = db.query(Item)
    if not include_deleted: q = q.filter(Item.deleted_at.is_(None))
    return q.order_by(Item.item_id).all()


def get_item(db: Session, item_id: int):
    item = db.query(Item).filter(Item.item_id == item_id).first()
    if not item: raise HTTPException(status_code=404, detail='Item not found')
    return item


def update_item(db: Session, item_id: int, payload: ItemUpdate, actor: AdminUser, photos: list[UploadFile] | None = None):
    item = get_item(db, item_id)
    if item.deleted_at is not None: raise HTTPException(status_code=400, detail='Cannot edit a soft-deleted item.')
    old = {'item_name': item.item_name, 'item_price': str(item.item_price), 'refs': [item.item_ref_photo1, item.item_ref_photo2, item.item_ref_photo3]}
    data = payload.model_dump(exclude_unset=True)
    if data.get('item_name'):
        dup = active_item_by_name(db, data['item_name'], exclude_item_id=item_id)
        if dup: raise HTTPException(status_code=409, detail='Active item name already exists.')
        item.item_name = data['item_name'].strip()
    if data.get('item_price') is not None:
        new_price = Decimal(data['item_price']); old_price = Decimal(item.item_price)
        if new_price != old_price:
            db.add(ItemPriceHistory(item_id=item.item_id, old_price=old_price, new_price=new_price))
            item.item_price = new_price
    if photos:
        if len(photos) != 3: raise HTTPException(status_code=400, detail='If changing photos, upload exactly 3 PNG reference photos.')
        paths = save_ref_photos(item.item_id, photos)
        item.item_ref_photo1, item.item_ref_photo2, item.item_ref_photo3 = paths
        item.model_status = 'needs_update'
        health_log(db, 'warning', f'{item.item_name} reference photos were replaced. Model update required.', item.item_id)
    db.commit(); db.refresh(item)
    action_log(db, actor, 'UPDATE_ITEM', 'items', item.item_id, old_values=old, new_values={'item_name': item.item_name, 'item_price': str(item.item_price), 'refs': [item.item_ref_photo1, item.item_ref_photo2, item.item_ref_photo3]})
    return item


def soft_delete_item(db: Session, item_id: int, actor: AdminUser):
    item = get_item(db, item_id)
    if item.deleted_at is not None: return item
    old = {'item_name': item.item_name, 'refs': [item.item_ref_photo1, item.item_ref_photo2, item.item_ref_photo3]}
    delete_item_refs(item_id)
    db.execute(Item.__table__.update().where(Item.item_id == item_id).values(item_status='deleted', model_status='needs_update', deleted_at=func.current_timestamp()))
    db.commit()
    health_log(db, 'warning', f'Item soft-deleted: {item.item_name}. Model update recommended.', item.item_id)
    action_log(db, actor, 'SOFT_DELETE_ITEM', 'items', item_id, old_values=old)
    return get_item(db, item_id)
