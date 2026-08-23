import os
import sys
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_DB = PROJECT_ROOT / 'database' / 'smartymart_scanner_check.db'
TEST_RUNTIME_ROOT = Path('/tmp/smartymart_scanner_runtime')
if TEST_DB.exists():
    TEST_DB.unlink()
if TEST_RUNTIME_ROOT.exists():
    shutil.rmtree(TEST_RUNTIME_ROOT)

os.environ['SMARTYMART_DATABASE_URL'] = f'sqlite:///{TEST_DB}'
os.environ['SMARTYMART_DEFAULT_ADMIN_USERNAME'] = 'Admin'
os.environ['SMARTYMART_DEFAULT_ADMIN_PASSWORD'] = 'ChangeMe123!'
os.environ['SMARTYMART_SECRET_KEY'] = 'smartymart-test-secret'
os.environ['SMARTYMART_SYNTHETIC_RUNTIME_ROOT'] = str(TEST_RUNTIME_ROOT)
os.environ['SMARTYMART_SYNTHETIC_IMAGES_PER_ITEM'] = os.getenv('SMARTYMART_SYNTHETIC_IMAGES_PER_ITEM', '2')
os.environ['SMARTYMART_YOLO_EPOCHS'] = os.getenv('SMARTYMART_YOLO_EPOCHS', '1')
os.environ['SMARTYMART_YOLO_PATIENCE'] = os.getenv('SMARTYMART_YOLO_PATIENCE', '1')
os.environ['SMARTYMART_YOLO_BATCH_SIZE'] = os.getenv('SMARTYMART_YOLO_BATCH_SIZE', '4')
os.environ['SMARTYMART_YOLO_BATCH_CAP'] = os.getenv('SMARTYMART_YOLO_BATCH_CAP', '4')
os.environ['SMARTYMART_YOLO_CONF_THRESHOLD'] = os.getenv('SMARTYMART_YOLO_CONF_THRESHOLD', '0.40')
os.environ['SMARTYMART_YOLO_SAVE_PERIOD'] = os.getenv('SMARTYMART_YOLO_SAVE_PERIOD', '-1')
os.environ['SMARTYMART_KEEP_DATASET_CACHE_AFTER_SUCCESS'] = os.getenv('SMARTYMART_KEEP_DATASET_CACHE_AFTER_SUCCESS', 'false')
os.environ['SMARTYMART_ALLOW_AUTO_BACKGROUNDS'] = 'false'
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.database import initialize_database, SessionLocal
from backend.app.models import InferenceSetting, TrainingRun, DatasetGenerationRun, ModelClassMetric, ModelTrainingArtifact, Transaction


def ok(cond, msg):
    if not cond:
        raise AssertionError(msg)


def main():
    initialize_database()
    db = SessionLocal()
    try:
        ok(db.query(InferenceSetting).count() >= 3, 'Inference settings were not seeded')
        db.query(TrainingRun).count()
        db.query(DatasetGenerationRun).count()
        db.query(ModelClassMetric).count()
        db.query(ModelTrainingArtifact).count()
        # Ensure the Scanner transaction cashier columns exist.
        db.query(Transaction).count()
    finally:
        db.close()

    client = TestClient(app)
    login = client.post('/auth/login', json={'username': 'Admin', 'password': 'ChangeMe123!'})
    ok(login.status_code == 200, f'Login failed: {login.text}')
    ok('user_id' in login.json(), 'Login response must include user_id for cashier persistence')
    token = login.json()['token']
    headers = {'Authorization': f'Bearer {token}'}

    runtime = client.get('/health/runtime-info')
    ok(runtime.status_code == 200, f'Runtime info failed: {runtime.text}')
    rj = runtime.json()
    ok('environment' in rj and 'device' in rj and 'memory' in rj, 'Runtime info missing environment/device/memory')

    estimate = client.get('/model-status/update-estimate', headers=headers)
    ok(estimate.status_code == 200, f'Update estimate failed: {estimate.text}')
    ej = estimate.json()
    ok(ej['training_config']['model'] == 'yolov8n.pt', 'Default model must be YOLOv8n')
    ok(ej['training_config']['hyperparameter_tuning'] is False, 'Hyperparameter tuning should be disabled')
    ok(float(ej['training_config']['confidence_threshold']) == 0.40, 'Inference threshold should default to 0.40')
    ok(int(ej['training_config']['save_period_epochs']) <= 0, 'Extra epoch checkpoint files should be disabled by default')

    inf = client.get('/inference/status')
    ok(inf.status_code == 200, f'Inference status failed: {inf.text}')
    ij = inf.json()
    ok(float(ij['confidence_threshold']) == 0.40, 'Inference endpoint threshold should default to 0.40')

    settings_update = client.patch('/inference/settings', json={'confidence_threshold': 0.25, 'iou_threshold': 0.40, 'stable_detection_seconds': 0.5}, headers=headers)
    ok(settings_update.status_code == 200, f'Inference settings update failed: {settings_update.text}')
    sj = settings_update.json()
    ok(abs(float(sj['confidence_threshold']) - 0.25) < 1e-9, 'Updated threshold was not persisted')
    settings_check = client.get('/inference/settings', headers=headers)
    ok(settings_check.status_code == 200, f'Inference settings read failed: {settings_check.text}')
    ok(abs(float(settings_check.json()['confidence_threshold']) - 0.25) < 1e-9, 'Inference settings did not round-trip')
    ok(ij.get('inference_device') == 'cpu', 'Customer inference should remain CPU-only')
    ok('pending_model_update_count' in ij, 'Inference status should report pending model update count')

    print('SCANNER CHECK PASSED')
    print('Environment:', rj.get('environment'))
    print('Device:', rj.get('device', {}).get('device_type'))
    print('Training config:', ej['training_config'])
    print('Inference status:', ij)


if __name__ == '__main__':
    main()
