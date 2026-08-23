import os, sys, time, shutil
from pathlib import Path
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_DB = PROJECT_ROOT / 'database' / 'smartymart_synthetic_check.db'
TEST_RUNTIME_ROOT = Path('/tmp/smartymart_synthetic_runtime')
if TEST_DB.exists():
    TEST_DB.unlink()
if TEST_RUNTIME_ROOT.exists():
    shutil.rmtree(TEST_RUNTIME_ROOT)

os.environ['SMARTYMART_DATABASE_URL'] = f'sqlite:///{TEST_DB}'
os.environ['SMARTYMART_DEFAULT_ADMIN_USERNAME'] = 'Admin'
os.environ['SMARTYMART_DEFAULT_ADMIN_PASSWORD'] = 'ChangeMe123!'
os.environ['SMARTYMART_SECRET_KEY'] = 'test-secret'
os.environ['SMARTYMART_SYNTHETIC_IMAGES_PER_ITEM'] = os.getenv('SMARTYMART_SYNTHETIC_IMAGES_PER_ITEM', '6')
os.environ['SMARTYMART_SYNTHETIC_IMAGE_SIZE'] = os.getenv('SMARTYMART_SYNTHETIC_IMAGE_SIZE', '640')
os.environ['SMARTYMART_SYNTHETIC_RUNTIME_ROOT'] = str(TEST_RUNTIME_ROOT)
os.environ['SMARTYMART_SYNTHETIC_COPY_FULL_DATASET_TO_DRIVE'] = 'false'
os.environ['SMARTYMART_ALLOW_AUTO_BACKGROUNDS'] = 'false'
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.database import initialize_database

initialize_database()
client = TestClient(app)


def ok(cond, msg):
    if not cond:
        raise AssertionError(msg)


def make_png(path: Path, color, shape='rect'):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new('RGBA', (360, 360), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    if shape == 'ellipse':
        d.ellipse((60, 40, 300, 320), fill=color + (255,), outline=(30, 30, 30, 255), width=6)
    else:
        d.rounded_rectangle((70, 40, 290, 320), radius=28, fill=color + (255,), outline=(30, 30, 30, 255), width=6)
    d.rectangle((120, 135, 240, 185), fill=(255, 255, 255, 230))
    img.save(path)


def make_bg(path: Path, color):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new('RGB', (800, 700), color)
    d = ImageDraw.Draw(img)
    for i in range(0, 800, 80):
        d.line((i, 0, i + 200, 700), fill=tuple(max(0, c - 30) for c in color), width=4)
    img.save(path)


def setup_backgrounds():
    root = PROJECT_ROOT / 'data/backgrounds'
    if root.exists():
        shutil.rmtree(root)
    make_bg(root / 'solid_colors/sample_solid.jpg', (230, 220, 210))
    make_bg(root / 'patterns/sample_pattern.jpg', (210, 225, 240))
    make_bg(root / 'real_life/sample_real.jpg', (190, 205, 180))


def setup_items(token):
    h = {'Authorization': f'Bearer {token}'}
    items = [
        ('Sample Product A', '25.00', (210, 60, 60), 'rect'),
        ('Sample Product B', '31.50', (60, 100, 210), 'ellipse'),
    ]
    for idx, (name, price, color, shape) in enumerate(items, start=1):
        temp_dir = PROJECT_ROOT / 'data/sample_uploads' / f'item_{idx}'
        files = {}
        open_files = []
        for ref_idx in range(1, 4):
            p = temp_dir / f'ref_{ref_idx:02d}.png'
            make_png(p, color, shape)
            fh = open(p, 'rb')
            open_files.append(fh)
            files[f'ref_photo{ref_idx}'] = (p.name, fh, 'image/png')
        r = client.post('/items/upload', data={'item_name': name, 'item_price': price}, files=files, headers=h)
        for fh in open_files:
            fh.close()
        ok(r.status_code == 200, f'Item upload failed: {r.text}')


def main():
    setup_backgrounds()
    r = client.post('/auth/login', json={'username': 'Admin', 'password': 'ChangeMe123!'})
    ok(r.status_code == 200, f'Login failed: {r.text}')
    token = r.json()['token']
    h = {'Authorization': f'Bearer {token}'}
    setup_items(token)

    estimate = client.get('/model-status/update-estimate', headers=h)
    ok(estimate.status_code == 200, f'Estimate failed: {estimate.text}')
    ok(estimate.json()['expected_images'] == 12, 'Expected images estimate should be 2 items x 6 images/item')

    r = client.post('/model-status/update-request', headers=h)
    ok(r.status_code == 200, f'Synthetic generation request failed: {r.text}')
    data = r.json()
    ok(data['status'] in {'started', 'already_running'}, f'Unexpected update status: {data}')
    job_id = data['job_id']

    job = None
    for _ in range(120):
        jr = client.get(f'/model-status/update-jobs/{job_id}', headers=h)
        ok(jr.status_code == 200, f'Job status failed: {jr.text}')
        job = jr.json()
        if job['status'] in {'completed', 'failed'}:
            break
        time.sleep(0.25)

    ok(job is not None, 'No job status returned')
    ok(job['status'] == 'completed', f'Job did not complete: {job}')
    summary = job['summary']
    drive_docs = Path(summary['drive_docs_dir'])
    runtime_latest = Path(summary['runtime_latest_dir'])

    ok((drive_docs / 'data.yaml').exists(), 'the workspace docs data.yaml missing')
    ok((drive_docs / 'generation_log.csv').exists(), 'the workspace docs generation_log.csv missing')
    ok((drive_docs / 'item_appearance_summary.csv').exists(), 'the workspace docs item_appearance_summary.csv missing')
    ok((drive_docs / 'sample_preview_grid.png').exists(), 'the workspace docs sample_preview_grid.png missing')
    ok((drive_docs / 'writeup_samples' / 'writeup_sample_manifest.csv').exists(), 'the workspace docs write-up sample manifest missing')
    ok(len(list((drive_docs / 'writeup_samples').rglob('*_bbox.jpg'))) > 0, 'No write-up bounding-box overlay samples generated')

    ok((runtime_latest / 'images').exists(), 'Runtime images folder missing')
    ok((runtime_latest / 'labels').exists(), 'Runtime labels folder missing')
    ok(len(list((runtime_latest / 'images').rglob('*.jpg'))) > 0, 'No runtime synthetic images generated')
    ok(len(list((runtime_latest / 'labels').rglob('*.txt'))) > 0, 'No runtime YOLO labels generated')
    ok(not (drive_docs / 'images').exists(), 'Full images folder should not be copied to the workspace docs by default')

    print('SYNTHETIC DATASET CHECK PASSED')
    print('Runtime synthetic dataset:', runtime_latest)
    print('the workspace documentation folder:', drive_docs)
    print('Generated images:', summary['actual_generated_images'])
    print('Check write-up samples:', drive_docs / 'writeup_samples')


if __name__ == '__main__':
    main()
