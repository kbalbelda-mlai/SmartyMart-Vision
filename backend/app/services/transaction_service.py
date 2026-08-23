from decimal import Decimal
from sqlalchemy.orm import Session
from fastapi import HTTPException
from backend.app.models import Item, Transaction, TransactionItem, AdminUser
from backend.app.schemas import TransactionCreate


def create_transaction(db: Session, payload: TransactionCreate):
    if not payload.items: raise HTTPException(status_code=400, detail='Transaction must contain at least one item.')
    cashier_user_id = payload.cashier_user_id
    cashier_name = (payload.cashier_username or '').strip() or None
    if cashier_user_id is not None:
        cashier = db.query(AdminUser).filter(AdminUser.user_id == cashier_user_id, AdminUser.deleted_at.is_(None), AdminUser.is_active.is_(True)).first()
        if not cashier:
            raise HTTPException(status_code=404, detail='Active cashier/user not found')
        cashier_name = cashier.username
    tx = Transaction(total_amount=Decimal('0.00'), total_item_count=0, cashier_user_id=cashier_user_id, cashier_username_snapshot=cashier_name)
    db.add(tx); db.flush()
    total = Decimal('0.00'); count = 0
    for line in payload.items:
        item = db.query(Item).filter(Item.item_id == line.item_id, Item.deleted_at.is_(None)).first()
        if not item: raise HTTPException(status_code=404, detail=f'Active item not found: {line.item_id}')
        price = Decimal(item.item_price); line_total = price * line.quantity
        total += line_total; count += line.quantity
        db.add(TransactionItem(transaction_id=tx.transaction_id, item_id=item.item_id, item_name_snapshot=item.item_name, item_price_snapshot=price, quantity=line.quantity, line_total=line_total, detection_confidence=line.detection_confidence))
    tx.total_amount = total; tx.total_item_count = count
    db.commit(); db.refresh(tx)
    return tx


def list_transactions(db: Session):
    return db.query(Transaction).order_by(Transaction.transaction_id.desc()).all()
