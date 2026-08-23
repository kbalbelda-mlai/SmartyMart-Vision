import os
import sys
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_DB = PROJECT_ROOT / 'database' / 'smartymart_training_check.db'
TEST_RUNTIME_ROOT = Path('/tmp/smartymart_training_runtime')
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
os.environ['SMARTYMART_ALLOW_AUTO_BACKGROUNDS'] = 'false'
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.database import initialize_database, SessionLocal
from backend.app.models import InferenceSetting, TrainingRun, DatasetGenerationRun, ModelClassMetric, ModelTrainingArtifact


def ok(cond, msg):
    if not cond:
        raise AssertionError(msg)


def main():
    initialize_database()
    db = SessionLocal()
    try:
        ok(db.query(InferenceSetting).count() >= 3, 'Inference settings were not seeded')
        # Ensure Model training tables exist and are queryable.
        db.query(TrainingRun).count()
        db.query(DatasetGenerationRun).count()
        db.query(ModelClassMetric).count()
        db.query(ModelTrainingArtifact).count()
    finally:
        db.close()

    client = TestClient(app)
    login = client.post('/auth/login', json={'username': 'Admin', 'password': 'ChangeMe123!'})
    ok(login.status_code == 200, f'Login failed: {login.text}')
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
    ok(ej['training_config']['requested_batch_size'] >= 1, 'Requested batch size missing')
    ok(ej['training_config']['batch_cap'] >= 1, 'Batch cap missing')
    ok(ej['training_config']['batch_fallback'] == 'power_of_two_halving', 'Batch fallback should use powers of two')

    print('MODEL TRAINING CHECK PASSED')
    print('Environment:', rj.get('environment'))
    print('Device:', rj.get('device', {}).get('device_type'))
    print('Training config:', ej['training_config'])


if __name__ == '__main__':
    main()
