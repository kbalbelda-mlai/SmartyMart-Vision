from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from typing import List
from backend.app.database import get_db
from backend.app.schemas import TransactionCreate, TransactionRead
from backend.app.services.transaction_service import create_transaction, list_transactions

router = APIRouter(prefix='/transactions', tags=['transactions'])

@router.post('', response_model=TransactionRead)
def add_transaction(payload: TransactionCreate, db: Session = Depends(get_db)):
    return create_transaction(db, payload)

@router.get('', response_model=List[TransactionRead])
def get_transactions(db: Session = Depends(get_db)):
    return list_transactions(db)
