import os
import sys
import shutil
from datetime import datetime
from decimal import Decimal
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_DB = PROJECT_ROOT / 'database' / 'smartymart_analytics_check.db'
TEST_RUNTIME_ROOT = Path('/tmp/smartymart_analytics_runtime')
if TEST_DB.exists():
    TEST_DB.unlink()
if TEST_RUNTIME_ROOT.exists():
    shutil.rmtree(TEST_RUNTIME_ROOT)

os.environ['SMARTYMART_DATABASE_URL'] = f'sqlite:///{TEST_DB}'
os.environ['SMARTYMART_DEFAULT_ADMIN_USERNAME'] = 'Admin'
os.environ['SMARTYMART_DEFAULT_ADMIN_PASSWORD'] = 'ChangeMe123!'
os.environ['SMARTYMART_SECRET_KEY'] = 'smartymart-test-secret'
os.environ['SMARTYMART_SYNTHETIC_RUNTIME_ROOT'] = str(TEST_RUNTIME_ROOT)
os.environ['SMARTYMART_YOLO_CONF_THRESHOLD'] = os.getenv('SMARTYMART_YOLO_CONF_THRESHOLD', '0.40')
os.environ['SMARTYMART_YOLO_SAVE_PERIOD'] = os.getenv('SMARTYMART_YOLO_SAVE_PERIOD', '-1')
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.database import initialize_database, SessionLocal
from backend.app.models import Item, Transaction, TransactionItem


def ok(cond, msg):
    if not cond:
        raise AssertionError(msg)


def seed_transaction_data():
    db = SessionLocal()
    try:
        item_a = Item(
            item_name='Sample Apple',
            item_price=Decimal('10.00'),
            item_ref_photo1='data/item_refs/ITEM000001/ref_01.png',
            item_ref_photo2='data/item_refs/ITEM000001/ref_02.png',
            item_ref_photo3='data/item_refs/ITEM000001/ref_03.png',
            item_confidence=0.95,
            model_status='trained',
        )
        item_b = Item(
            item_name='Sample Milk',
            item_price=Decimal('35.00'),
            item_ref_photo1='data/item_refs/ITEM000002/ref_01.png',
            item_ref_photo2='data/item_refs/ITEM000002/ref_02.png',
            item_ref_photo3='data/item_refs/ITEM000002/ref_03.png',
            item_confidence=0.93,
            model_status='trained',
        )
        db.add_all([item_a, item_b])
        db.flush()
        tx = Transaction(
            transaction_datetime=datetime(2026, 8, 23, 10, 0, 0),
            total_amount=Decimal('55.00'),
            total_item_count=3,
            cashier_username_snapshot='CashierOne',
        )
        db.add(tx)
        db.flush()
        db.add_all([
            TransactionItem(transaction_id=tx.transaction_id, item_id=item_a.item_id, item_name_snapshot=item_a.item_name, item_price_snapshot=Decimal('10.00'), quantity=2, line_total=Decimal('20.00'), detection_confidence=0.88),
            TransactionItem(transaction_id=tx.transaction_id, item_id=item_b.item_id, item_name_snapshot=item_b.item_name, item_price_snapshot=Decimal('35.00'), quantity=1, line_total=Decimal('35.00'), detection_confidence=0.91),
        ])
        db.commit()
    finally:
        db.close()


def main():
    initialize_database()
    seed_transaction_data()
    client = TestClient(app)
    login = client.post('/auth/login', json={'username': 'Admin', 'password': 'ChangeMe123!'})
    ok(login.status_code == 200, f'Login failed: {login.text}')
    token = login.json()['token']
    headers = {'Authorization': f'Bearer {token}'}

    resp = client.get('/dashboard/analytics?total_start_date=2026-08-20&total_end_date=2026-08-25&item_start_date=2026-08-21&item_window_days=5&card_date=2026-08-23', headers=headers)
    ok(resp.status_code == 200, f'Analytics endpoint failed: {resp.text}')
    data = resp.json()
    ok('total_sales_series' in data and 'item_sales_series' in data and 'cards' in data, 'Analytics response missing required sections')
    ok(data['cards']['number_of_transactions'] == 1, 'Selected-date transaction card is incorrect')
    ok(data['cards']['items_sold'] == 3, 'Selected-date items-sold card is incorrect')
    ok(abs(float(data['cards']['total_sales']) - 55.0) < 1e-6, 'Selected-date total sales card is incorrect')
    ok(any(r['date'] == '2026-08-23' and abs(float(r['total_sales']) - 55.0) < 1e-6 for r in data['total_sales_series']), 'Total sales series did not include seeded sale')
    ok(any(r['item_name'] == 'Sample Apple' and int(r['item_count']) == 2 for r in data['item_sales_series']), 'Item sales series did not include seeded item quantity')
    print('ANALYTICS CHECK PASSED')
    print('Cards:', data['cards'])
    print('Item names:', data['item_names'])


if __name__ == '__main__':
    main()
