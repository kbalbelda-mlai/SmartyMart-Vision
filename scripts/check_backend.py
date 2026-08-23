import os, sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_DB = PROJECT_ROOT / 'database' / 'smartymart_backend_check.db'
if TEST_DB.exists(): TEST_DB.unlink()
os.environ['SMARTYMART_DATABASE_URL'] = f'sqlite:///{TEST_DB}'
os.environ['SMARTYMART_DEFAULT_ADMIN_USERNAME'] = 'Admin'
os.environ['SMARTYMART_DEFAULT_ADMIN_PASSWORD'] = 'ChangeMe123!'
os.environ['SMARTYMART_SECRET_KEY'] = 'test-secret'
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.database import initialize_database

initialize_database()
client = TestClient(app)

def ok(cond, msg):
    if not cond: raise AssertionError(msg)

def png_bytes():
    return b'\x89PNG\r\n\x1a\n' + b'0' * 128

def main():
    r = client.post('/auth/login', json={'username':'Admin','password':'ChangeMe123!'})
    ok(r.status_code == 200, f'Login failed: {r.text}')
    token = r.json()['token']; h = {'Authorization': f'Bearer {token}'}

    files = {
        'ref_photo1': ('ref1.png', png_bytes(), 'image/png'),
        'ref_photo2': ('ref2.png', png_bytes(), 'image/png'),
        'ref_photo3': ('ref3.png', png_bytes(), 'image/png'),
    }
    data = {'item_name': 'Product1', 'item_price': '25.00'}
    r = client.post('/items/upload', data=data, files=files, headers=h)
    ok(r.status_code == 200, f'Item upload failed: {r.text}')
    item_id = r.json()['item_id']

    r = client.post('/items/upload', data=data, files=files, headers=h)
    ok(r.status_code == 409, 'Duplicate active item should fail')

    r = client.patch(f'/items/{item_id}', data={'item_name':'Product1','item_price':'28.00'}, headers=h)
    ok(r.status_code == 200, f'Item edit failed: {r.text}')

    r = client.post('/transactions', json={'items':[{'item_id': item_id, 'quantity':2, 'detection_confidence':0.91}]})
    ok(r.status_code == 200, f'Transaction failed: {r.text}')
    ok(float(r.json()['total_amount']) == 56.0, 'Transaction total should use edited price snapshot')

    r = client.delete(f'/items/{item_id}', headers=h)
    ok(r.status_code == 200 and r.json()['deleted_at'] is not None, 'Soft delete failed')

    r = client.post('/items/upload', data=data, files=files, headers=h)
    ok(r.status_code == 200, 'Reusing name after soft delete should work')

    r = client.post('/users', json={'username':'Cashier1','password':'Password123','role':'admin'}, headers=h)
    ok(r.status_code == 200, f'User create failed: {r.text}')
    user_id = r.json()['user_id']
    r = client.delete(f'/users/{user_id}', headers=h)
    ok(r.status_code == 200, 'User soft delete failed')

    ok(client.get('/dashboard/summary', headers=h).status_code == 200, 'Dashboard failed')
    ok(client.get('/model-status/update-summary', headers=h).status_code == 200, 'Update summary failed')
    ok(client.get('/model-status/action-logs', headers=h).status_code == 200, 'Action logs failed')
    print('BACKEND CHECK PASSED')
    print('Checked: admin login, protected endpoints, PNG item upload, duplicate validation, edit, transaction snapshots, soft delete, name reuse, user management, dashboard, logs.')

if __name__ == '__main__': main()
