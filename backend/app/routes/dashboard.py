from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from backend.app.database import get_db
from backend.app.security import get_current_user
from backend.app.services.dashboard_service import summary, rows, analytics

router = APIRouter(prefix='/dashboard', tags=['dashboard'])

@router.get('/summary')
def get_summary(db: Session = Depends(get_db), user=Depends(get_current_user)):
    return summary(db)

@router.get('/analytics')
def get_analytics(
    total_start_date: str | None = Query(default=None),
    total_end_date: str | None = Query(default=None),
    item_start_date: str | None = Query(default=None),
    card_date: str | None = Query(default=None),
    item_window_days: int = Query(default=5, ge=1, le=14),
    db: Session = Depends(get_db),
    user=Depends(get_current_user),
):
    return analytics(
        db,
        total_start_date=total_start_date,
        total_end_date=total_end_date,
        item_start_date=item_start_date,
        card_date=card_date,
        item_window_days=item_window_days,
    )

@router.get('/daily-sales')
def daily_sales(db: Session = Depends(get_db), user=Depends(get_current_user)):
    return rows(db, 'SELECT * FROM daily_sales_summary')

@router.get('/item-sales')
def item_sales(db: Session = Depends(get_db), user=Depends(get_current_user)):
    return rows(db, 'SELECT * FROM item_sales_summary')

@router.get('/active-items')
def active_items(db: Session = Depends(get_db), user=Depends(get_current_user)):
    return rows(db, 'SELECT * FROM active_item_roster')

@router.get('/model-health')
def health(db: Session = Depends(get_db), user=Depends(get_current_user)):
    return rows(db, 'SELECT * FROM model_health_summary')
