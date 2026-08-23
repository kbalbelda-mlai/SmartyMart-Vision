"""Direct model inference tester for SmartyMart-Vision.

This script runs outside the browser UI so we can isolate whether failures come
from the trained YOLO model, class mapping, or the live webcam/frontend loop.
It looks for the latest saved model, samples a few available test images, saves
annotated outputs, and writes raw detection logs.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except Exception:
        return str(path)


def _normalise(text: str) -> str:
    return str(text or '').strip().lower().replace('_', ' ')


def _find_model() -> Path | None:
    candidates = [
        PROJECT_ROOT / 'models' / 'latest' / 'best.pt',
        PROJECT_ROOT / 'models' / 'latest' / 'last.pt',
    ]
    workspace = PROJECT_ROOT / 'training_runs' / '_yolo_workspace'
    if workspace.exists():
        candidates.extend(sorted(workspace.rglob('best.pt'), key=lambda p: p.stat().st_mtime, reverse=True))
        candidates.extend(sorted(workspace.rglob('last.pt'), key=lambda p: p.stat().st_mtime, reverse=True))
    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def _find_images(limit_per_group: int = 3) -> list[tuple[str, Path]]:
    groups: list[tuple[str, Path]] = [
        ('manual_test', PROJECT_ROOT / 'test_inference_inputs'),
        ('latest_writeup', PROJECT_ROOT / 'data' / 'synthetic_temp' / 'latest_run' / 'writeup_samples'),
        ('training_writeup', PROJECT_ROOT / 'training_runs'),
        ('dataset_cache_val', PROJECT_ROOT / 'training_runs' / '_dataset_cache'),
    ]
    selected: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    for group_name, root in groups:
        if not root.exists():
            continue
        if group_name == 'training_writeup':
            files = [p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and 'writeup_samples' in str(p)]
        elif group_name == 'dataset_cache_val':
            files = [p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and (('/images/val/' in str(p).replace('\\', '/')) or ('/images/test/' in str(p).replace('\\', '/')))]
            if not files:
                files = [p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and '/images/' in str(p).replace('\\', '/')]
        else:
            files = [p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        files = sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)
        count = 0
        for path in files:
            if path in seen:
                continue
            selected.append((group_name, path))
            seen.add(path)
            count += 1
            if count >= limit_per_group:
                break
    return selected[:12]


def _db_item_names() -> list[str]:
    try:
        from backend.app.database import initialize_database, SessionLocal
        from backend.app.models import Item
        initialize_database()
        db = SessionLocal()
        try:
            rows = db.query(Item).filter(Item.deleted_at.is_(None)).order_by(Item.item_id).all()
            return [str(row.item_name) for row in rows]
        finally:
            db.close()
    except Exception:
        return []


def _setting_threshold() -> float:
    try:
        from backend.app.database import SessionLocal
        from backend.app.models import InferenceSetting
        db = SessionLocal()
        try:
            row = db.query(InferenceSetting).filter(InferenceSetting.setting_key == 'confidence_threshold').first()
            return float(row.setting_value) if row else float(os.getenv('SMARTYMART_YOLO_CONF_THRESHOLD', '0.40'))
        finally:
            db.close()
    except Exception:
        return float(os.getenv('SMARTYMART_YOLO_CONF_THRESHOLD', '0.40'))


def main() -> int:
    output_dir = PROJECT_ROOT / 'reports' / 'inference_tester'
    output_dir.mkdir(parents=True, exist_ok=True)
    run_stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    model_path = _find_model()
    summary: dict[str, Any] = {
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'model_path': _rel(model_path) if model_path else None,
        'output_dir': _rel(output_dir),
        'images_tested': 0,
        'total_detections': 0,
        'notes': [],
    }
    if not model_path:
        summary['notes'].append('No model found at models/latest/best.pt, models/latest/last.pt, or training_runs/_yolo_workspace/**/weights.')
        (output_dir / 'inference_tester_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        print('No trained model found yet. Run Update Model first.')
        return 0

    images = _find_images()
    manual_dir = PROJECT_ROOT / 'test_inference_inputs'
    manual_dir.mkdir(parents=True, exist_ok=True)
    if not images:
        summary['notes'].append(f'No test images found. Add manual images to {_rel(manual_dir)} or generate/train first.')
        (output_dir / 'inference_tester_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        print('No test images found.')
        print('Put manual test photos here:', manual_dir)
        return 0

    try:
        from ultralytics import YOLO  # type: ignore
    except Exception as exc:
        print('Ultralytics is not installed or could not be imported:', exc)
        return 1

    model = YOLO(str(model_path))
    try:
        model.to('cpu')
    except Exception:
        pass

    class_names = getattr(model, 'names', {}) or {}
    if isinstance(class_names, dict):
        ordered_class_names = [str(v) for _, v in sorted(class_names.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else str(kv[0]))]
    else:
        ordered_class_names = [str(v) for v in class_names]
    item_names = _db_item_names()
    class_lookup = {_normalise(name) for name in ordered_class_names}
    matched_items = [name for name in item_names if _normalise(name) in class_lookup]
    threshold = _setting_threshold()
    probe_threshold = 0.05

    rows: list[dict[str, Any]] = []
    annotated_dir = output_dir / f'annotated_{run_stamp}'
    annotated_dir.mkdir(parents=True, exist_ok=True)

    print('Model:', model_path)
    print('Model classes:', len(ordered_class_names), ordered_class_names[:20])
    print('Active item matches:', f'{len(matched_items)}/{len(item_names)}')
    print('Admin confidence threshold:', threshold)
    print('Probe threshold for this tester:', probe_threshold)
    print('Annotated outputs:', annotated_dir)

    for idx, (group, image_path) in enumerate(images, start=1):
        print(f'[{idx}/{len(images)}] Testing {group}: {_rel(image_path)}')
        try:
            results = model.predict(source=str(image_path), imgsz=int(os.getenv('SMARTYMART_YOLO_IMGSZ', '640')), conf=probe_threshold, iou=0.45, device='cpu', verbose=False)
        except Exception as exc:
            rows.append({'group': group, 'image': _rel(image_path), 'error': str(exc)})
            print('  ERROR:', exc)
            continue
        for result_idx, result in enumerate(results):
            plotted = result.plot()
            try:
                from PIL import Image
                out_path = annotated_dir / f'{idx:02d}_{image_path.stem}_annotated.jpg'
                Image.fromarray(plotted[..., ::-1] if getattr(plotted, 'shape', None) is not None else plotted).save(out_path, quality=90)
            except Exception:
                out_path = None
            boxes = getattr(result, 'boxes', None)
            count = 0 if boxes is None else len(boxes)
            summary['total_detections'] += int(count)
            print('  detections:', count, '| annotated:', _rel(out_path) if out_path else 'not saved')
            if boxes is None or count == 0:
                rows.append({'group': group, 'image': _rel(image_path), 'detections': 0, 'annotated': _rel(out_path) if out_path else ''})
                continue
            for box in boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                class_name = str(class_names.get(cls_id, cls_id)) if isinstance(class_names, dict) else str(class_names[cls_id])
                xyxy = [float(x) for x in box.xyxy[0].tolist()]
                rows.append({
                    'group': group,
                    'image': _rel(image_path),
                    'detections': count,
                    'class_id': cls_id,
                    'class_name': class_name,
                    'confidence': conf,
                    'passes_admin_threshold': conf >= threshold,
                    'bbox_x1': xyxy[0],
                    'bbox_y1': xyxy[1],
                    'bbox_x2': xyxy[2],
                    'bbox_y2': xyxy[3],
                    'annotated': _rel(out_path) if out_path else '',
                })
                print(f'    - {class_name}: {conf:.3f} | passes admin threshold={conf >= threshold}')

    summary.update({
        'images_tested': len(images),
        'model_class_count': len(ordered_class_names),
        'model_classes_preview': ordered_class_names[:50],
        'active_item_count': len(item_names),
        'matched_active_item_count': len(matched_items),
        'admin_confidence_threshold': threshold,
        'probe_threshold': probe_threshold,
        'annotated_dir': _rel(annotated_dir),
    })
    csv_path = output_dir / 'inference_tester_detections.csv'
    json_path = output_dir / 'inference_tester_summary.json'
    fieldnames = sorted({key for row in rows for key in row.keys()}) or ['message']
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('\nSaved detection CSV:', csv_path)
    print('Saved summary JSON:', json_path)
    print('Tester complete.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
