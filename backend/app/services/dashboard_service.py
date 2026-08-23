from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any

from sqlalchemy import text
from sqlalchemy.orm import Session


def rows(db: Session, sql: str):
    return [dict(r._mapping) for r in db.execute(text(sql)).fetchall()]


def _parse_date(value: str | None, fallback: date) -> date:
    if not value:
        return fallback
    try:
        return datetime.strptime(value, '%Y-%m-%d').date()
    except Exception:
        return fallback


def _date_list(start: date, end: date) -> list[str]:
    if end < start:
        start, end = end, start
    days = min((end - start).days, 120)
    return [(start + timedelta(days=i)).isoformat() for i in range(days + 1)]


def summary(db: Session):
    r = db.execute(text('SELECT COUNT(*) AS total_transactions, COALESCE(SUM(total_amount),0) AS total_sales, COALESCE(SUM(total_item_count),0) AS total_items_sold FROM transactions')).first()
    active = db.execute(text('SELECT COUNT(*) AS c FROM items WHERE deleted_at IS NULL')).first().c
    warnings = db.execute(text("SELECT COUNT(*) AS c FROM model_health_logs WHERE resolved_at IS NULL AND severity IN ('warning','error')")).first().c
    users = db.execute(text('SELECT COUNT(*) AS c FROM admin_users WHERE deleted_at IS NULL')).first().c
    return {'total_transactions': r.total_transactions, 'total_sales': float(r.total_sales or 0), 'total_items_sold': r.total_items_sold or 0, 'active_items': active, 'active_users': users, 'open_health_warnings': warnings}


def analytics(
    db: Session,
    *,
    total_start_date: str | None = None,
    total_end_date: str | None = None,
    item_start_date: str | None = None,
    card_date: str | None = None,
    item_window_days: int = 5,
) -> dict[str, Any]:
    """Return the one-page dashboard analytics used by the Admin dashboard.

    This intentionally exposes only aggregate information: total sales trend,
    item-count distribution in a small adjustable window, and selected-date
    name cards. It avoids receipts, transaction details, export logs, and
    cashier/user transaction history for this 
    """
    today = date.today()
    total_end = _parse_date(total_end_date, today)
    total_start = _parse_date(total_start_date, total_end - timedelta(days=13))
    if total_start > total_end:
        total_start, total_end = total_end, total_start

    item_window_days = max(1, min(int(item_window_days or 5), 14))
    item_start = _parse_date(item_start_date, today - timedelta(days=item_window_days - 1))
    item_end = item_start + timedelta(days=item_window_days - 1)
    selected = _parse_date(card_date, today)

    total_rows = db.execute(
        text(
            """
            SELECT DATE(transaction_datetime) AS sales_date,
                   COALESCE(SUM(total_amount), 0) AS total_sales
            FROM transactions
            WHERE DATE(transaction_datetime) BETWEEN :start AND :end
            GROUP BY DATE(transaction_datetime)
            ORDER BY sales_date
            """
        ),
        {'start': total_start.isoformat(), 'end': total_end.isoformat()},
    ).fetchall()
    total_map = {str(r.sales_date): float(r.total_sales or 0) for r in total_rows}
    total_sales_series = [
        {'date': day, 'total_sales': round(total_map.get(day, 0.0), 2)}
        for day in _date_list(total_start, total_end)
    ]

    item_rows = db.execute(
        text(
            """
            SELECT DATE(t.transaction_datetime) AS sales_date,
                   ti.item_name_snapshot AS item_name,
                   COALESCE(SUM(ti.quantity), 0) AS item_count
            FROM transactions t
            JOIN transaction_items ti ON ti.transaction_id = t.transaction_id
            WHERE DATE(t.transaction_datetime) BETWEEN :start AND :end
            GROUP BY DATE(t.transaction_datetime), ti.item_name_snapshot
            ORDER BY sales_date, item_name
            """
        ),
        {'start': item_start.isoformat(), 'end': item_end.isoformat()},
    ).fetchall()

    item_totals: dict[str, int] = {}
    item_map: dict[tuple[str, str], int] = {}
    for r in item_rows:
        item_name = str(r.item_name or 'Item')
        day = str(r.sales_date)
        qty = int(r.item_count or 0)
        item_totals[item_name] = item_totals.get(item_name, 0) + qty
        item_map[(day, item_name)] = qty

    top_items = [name for name, _ in sorted(item_totals.items(), key=lambda x: (-x[1], x[0].lower()))[:8]]
    item_days = _date_list(item_start, item_end)
    item_sales_series = []
    for day in item_days:
        for item_name in top_items:
            item_sales_series.append({'date': day, 'item_name': item_name, 'item_count': item_map.get((day, item_name), 0)})

    card = db.execute(
        text(
            """
            SELECT COUNT(transaction_id) AS number_of_transactions,
                   COALESCE(SUM(total_item_count), 0) AS items_sold,
                   COALESCE(SUM(total_amount), 0) AS total_sales
            FROM transactions
            WHERE DATE(transaction_datetime) = :day
            """
        ),
        {'day': selected.isoformat()},
    ).first()

    return {
        'filters': {
            'total_start_date': total_start.isoformat(),
            'total_end_date': total_end.isoformat(),
            'item_start_date': item_start.isoformat(),
            'item_end_date': item_end.isoformat(),
            'item_window_days': item_window_days,
            'card_date': selected.isoformat(),
        },
        'cards': {
            'date': selected.isoformat(),
            'total_sales': round(float(card.total_sales or 0), 2),
            'items_sold': int(card.items_sold or 0),
            'number_of_transactions': int(card.number_of_transactions or 0),
        },
        'total_sales_series': total_sales_series,
        'item_sales_series': item_sales_series,
        'item_names': top_items,
        'item_dates': item_days,
    }
