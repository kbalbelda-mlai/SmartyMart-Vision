from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any
import base64
import io
from datetime import datetime

from PIL import Image
from sqlalchemy.orm import Session
from sqlalchemy import func

from backend.app.config import settings
from backend.app.models import Item, ModelVersion, InferenceSetting

_MODEL_CACHE: dict[str, Any] = {'path': None, 'model': None, 'error': None, 'device': 'cpu'}


def _setting_float(db: Session, key: str, default: float) -> float:
    row = db.query(InferenceSetting).filter(InferenceSetting.setting_key == key).first()
    try:
        return float(row.setting_value) if row is not None else float(default)
    except Exception:
        return float(default)



def _set_setting_value(db: Session, key: str, value: float | str) -> None:
    row = db.query(InferenceSetting).filter(InferenceSetting.setting_key == key).first()
    value_text = str(value)
    if row is None:
        db.add(InferenceSetting(setting_key=key, setting_value=value_text))
    else:
        row.setting_value = value_text


def update_inference_settings(db: Session, payload: dict[str, Any]) -> dict[str, Any]:
    """Persist admin-editable inference settings.

    The Customer scanner reads these values from the backend instead of relying
    on hard-coded frontend constants, so hosted runtime reruns keep the selected threshold.
    """
    allowed = {
        'confidence_threshold': (0.01, 1.0),
        'iou_threshold': (0.01, 1.0),
        'stable_detection_seconds': (0.1, 10.0),
    }
    for key, value in payload.items():
        if key not in allowed:
            continue
        try:
            numeric = float(value)
        except Exception as exc:
            raise ValueError(f'{key} must be numeric') from exc
        low, high = allowed[key]
        if not (low <= numeric <= high):
            raise ValueError(f'{key} must be between {low} and {high}')
        _set_setting_value(db, key, numeric)
    db.commit()
    return inference_status(db)

def active_model_path(db: Session) -> Path | None:
    # Prefer the explicit latest model folder because this is what the UI and
    # inference workflow are expected to use after a successful model update.
    # The active database record is kept as a fallback for older runs.
    row = db.query(ModelVersion).filter(ModelVersion.status == 'active').order_by(ModelVersion.model_version_id.desc()).first()
    candidates: list[Path] = [
        settings.project_root / settings.model_artifact_dir / 'latest' / 'best.pt',
        settings.project_root / settings.model_artifact_dir / 'latest' / 'last.pt',
    ]
    if row and row.model_path:
        candidates.append(Path(row.model_path))
    for candidate in candidates:
        candidate = candidate if candidate.is_absolute() else settings.project_root / candidate
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def _load_model(path: Path):
    global _MODEL_CACHE
    path_str = str(path)
    if _MODEL_CACHE.get('path') == path_str and _MODEL_CACHE.get('model') is not None:
        return _MODEL_CACHE['model']
    try:
        from ultralytics import YOLO  # type: ignore
        model = YOLO(path_str)
        # Scanner.2 rule: customer inference always runs on CPU.
        # Training may use CUDA/MPS, but the live POS inference path is intentionally lightweight and stable.
        try:
            model.to('cpu')
        except Exception:
            pass
        _MODEL_CACHE = {'path': path_str, 'model': model, 'error': None, 'device': 'cpu'}
        return model
    except Exception as exc:
        _MODEL_CACHE = {'path': path_str, 'model': None, 'error': str(exc)}
        raise


def _decode_data_url(image_data: str) -> Image.Image:
    if ',' in image_data and image_data.strip().startswith('data:'):
        image_data = image_data.split(',', 1)[1]
    raw = base64.b64decode(image_data)
    return Image.open(io.BytesIO(raw)).convert('RGB')


def _item_lookup(db: Session) -> dict[str, Item]:
    rows = db.query(Item).filter(Item.deleted_at.is_(None)).all()
    result: dict[str, Item] = {}
    for item in rows:
        result[str(item.item_name).strip().lower()] = item
        result[str(item.item_id)] = item
        result[f'item{int(item.item_id):06d}'.lower()] = item
        result[f'item{int(item.item_id):03d}'.lower()] = item
    return result


def _save_inference_debug_images(img: Image.Image, detections: list[dict[str, Any]]) -> tuple[str | None, str | None]:
    """Save the last raw webcam frame and an annotated debug copy.

    These files are intentionally lightweight and overwritten on every request.
    They are used only to confirm that browser frames reach the backend and that
    YOLO boxes are being produced before cart-acceptance logic is applied.
    """
    try:
        from PIL import ImageDraw, ImageFont
        debug_dir = settings.project_root / settings.synthetic_temp_dir / 'inference_debug'
        debug_dir.mkdir(parents=True, exist_ok=True)
        raw_path = debug_dir / 'last_frame.jpg'
        annotated_path = debug_dir / 'last_annotated_frame.jpg'
        img.save(raw_path, quality=82)
        annotated = img.copy()
        draw = ImageDraw.Draw(annotated)
        w, h = annotated.size
        for row in detections:
            try:
                x1n, y1n, x2n, y2n = row['bbox_xyxy_norm']
                x1, y1, x2, y2 = int(x1n * w), int(y1n * h), int(x2n * w), int(y2n * h)
                color = (26, 155, 99) if row.get('item_id') and row.get('passes_threshold') else (245, 162, 58) if row.get('passes_threshold') else (220, 69, 57)
                label = f"{row.get('item_name', 'unknown')} {float(row.get('confidence', 0))*100:.0f}%"
                draw.rectangle([x1, y1, x2, y2], outline=color, width=4)
                text_box = draw.textbbox((x1, max(0, y1 - 22)), label)
                draw.rectangle(text_box, fill=color)
                draw.text((x1, max(0, y1 - 22)), label, fill=(255,255,255))
            except Exception:
                continue
        annotated.save(annotated_path, quality=86)
        return str(raw_path.relative_to(settings.project_root)), str(annotated_path.relative_to(settings.project_root))
    except Exception:
        return None, None


def detect_frame(db: Session, image_data: str, confidence_threshold: float | None = None, iou_threshold: float | None = None) -> dict[str, Any]:
    conf = float(confidence_threshold if confidence_threshold is not None else _setting_float(db, 'confidence_threshold', settings.yolo_conf_threshold))
    iou = float(iou_threshold if iou_threshold is not None else _setting_float(db, 'iou_threshold', settings.yolo_iou_threshold))
    # Probe lower than the acceptance threshold so the UI can show raw YOLO boxes
    # and prove whether the model is detecting anything at all.
    raw_probe_conf = max(0.01, min(conf, 0.05))
    model_path = active_model_path(db)
    if not model_path:
        return {
            'model_available': False,
            'model_path': None,
            'confidence_threshold': conf,
            'iou_threshold': iou,
            'raw_probe_threshold': raw_probe_conf,
            'detections': [],
            'raw_detection_count': 0,
            'matched_detection_count': 0,
            'message': 'No trained model found yet. Complete Update Model first.',
        }
    try:
        model = _load_model(model_path)
        img = _decode_data_url(image_data)
        w, h = img.size
        # Force CPU for inference even when CUDA is available. The model is run
        # with a low raw probe threshold; the frontend/backend still mark which
        # boxes pass the actual acceptance threshold.
        results = model.predict(img, imgsz=int(settings.yolo_imgsz), conf=raw_probe_conf, iou=iou, device='cpu', verbose=False)
        names = getattr(model, 'names', {}) or {}
        lookup = _item_lookup(db)
        detections: list[dict[str, Any]] = []
        for result in results:
            boxes = getattr(result, 'boxes', None)
            if boxes is None:
                continue
            for box in boxes:
                try:
                    cls_id = int(box.cls[0].item())
                    score = float(box.conf[0].item())
                    x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                except Exception:
                    continue
                class_name = str(names.get(cls_id, cls_id))
                item = lookup.get(class_name.strip().lower())
                if item is None:
                    item = lookup.get(class_name.replace('_', ' ').strip().lower())
                passes = score >= conf
                matched = item is not None
                if matched and passes:
                    debug_status = 'eligible_for_cart'
                elif matched and not passes:
                    debug_status = 'matched_below_threshold'
                elif passes:
                    debug_status = 'unmatched_class'
                else:
                    debug_status = 'raw_below_threshold'
                detections.append({
                    'item_id': int(item.item_id) if item else None,
                    'item_name': item.item_name if item else class_name,
                    'item_price': Decimal(item.item_price) if item else None,
                    'confidence': score,
                    'class_id': cls_id,
                    'bbox_xyxy_norm': [
                        max(0.0, min(1.0, x1 / max(1, w))),
                        max(0.0, min(1.0, y1 / max(1, h))),
                        max(0.0, min(1.0, x2 / max(1, w))),
                        max(0.0, min(1.0, y2 / max(1, h))),
                    ],
                    'passes_threshold': passes,
                    'matched_active_item': matched,
                    'debug_status': debug_status,
                })
        detections.sort(key=lambda row: row['confidence'], reverse=True)
        debug_frame, debug_annotated = _save_inference_debug_images(img, detections)
        matched_count = sum(1 for row in detections if row.get('item_id') is not None)
        eligible_count = sum(1 for row in detections if row.get('item_id') is not None and row.get('passes_threshold'))
        if not detections:
            msg = f'Frame received. YOLO returned 0 boxes at raw probe threshold {raw_probe_conf:.2f}.'
        elif eligible_count:
            top = next(row for row in detections if row.get('item_id') is not None and row.get('passes_threshold'))
            msg = f"Frame received. Eligible item detected: {top['item_name']} at {top['confidence']*100:.0f}%."
        else:
            top = detections[0]
            msg = f"Frame received. Raw box found: {top['item_name']} at {top['confidence']*100:.0f}% ({top.get('debug_status')})."
        return {
            'model_available': True,
            'model_path': str(model_path),
            'confidence_threshold': conf,
            'iou_threshold': iou,
            'raw_probe_threshold': raw_probe_conf,
            'frame_width': w,
            'frame_height': h,
            'raw_detection_count': len(detections),
            'matched_detection_count': matched_count,
            'detections': detections,
            'debug_frame_path': debug_frame,
            'debug_annotated_frame_path': debug_annotated,
            'inference_device': 'cpu',
            'message': msg,
        }
    except Exception as exc:
        return {
            'model_available': False,
            'model_path': str(model_path),
            'confidence_threshold': conf,
            'iou_threshold': iou,
            'raw_probe_threshold': raw_probe_conf,
            'detections': [],
            'raw_detection_count': 0,
            'matched_detection_count': 0,
            'inference_device': 'cpu',
            'message': f'Inference failed: {exc}',
        }


def _human_bytes(size: int | float | None) -> str | None:
    if size is None:
        return None
    try:
        value = float(size)
    except Exception:
        return None
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if value < 1024 or unit == 'TB':
            return f'{value:.1f} {unit}' if unit != 'B' else f'{int(value)} B'
        value /= 1024
    return None


def _normalise_label(value: str) -> str:
    return str(value or '').strip().lower().replace('_', ' ')


def _model_name_list(model: Any) -> list[str]:
    names = getattr(model, 'names', {}) or {}
    if isinstance(names, dict):
        def key_fn(item):
            try:
                return int(item[0])
            except Exception:
                return str(item[0])
        return [str(v) for _, v in sorted(names.items(), key=key_fn)]
    if isinstance(names, (list, tuple)):
        return [str(v) for v in names]
    return []


def _model_diagnostics(db: Session, path: Path | None) -> dict[str, Any]:
    active_items = db.query(Item).filter(Item.deleted_at.is_(None)).order_by(Item.item_id).all()
    active_names = [str(item.item_name) for item in active_items]
    active_lookup = {_normalise_label(name) for name in active_names}
    active_lookup.update({f'item{int(item.item_id):06d}' for item in active_items})
    active_lookup.update({f'item{int(item.item_id):03d}' for item in active_items})

    details: dict[str, Any] = {
        'model_file_name': None,
        'model_file_size_human': None,
        'model_modified_at': None,
        'model_class_count': 0,
        'model_classes_preview': [],
        'model_matched_item_count': 0,
        'model_unmatched_active_items': active_names,
        'model_unmatched_classes_preview': [],
        'model_warning': False,
        'model_status_message': 'No trained model file was found. Complete Update Model first.',
    }
    if not path:
        details['model_warning'] = True
        return details

    try:
        stat = path.stat()
        details['model_file_name'] = path.name
        details['model_file_size_human'] = _human_bytes(stat.st_size)
        details['model_modified_at'] = datetime.fromtimestamp(stat.st_mtime).isoformat(timespec='seconds')
    except Exception:
        pass

    class_names: list[str] = []
    load_error: str | None = None
    try:
        model = _load_model(path)
        class_names = _model_name_list(model)
    except Exception as exc:
        load_error = str(exc)

    details['model_class_count'] = len(class_names)
    details['model_classes_preview'] = class_names[:20]
    if load_error:
        details['model_warning'] = True
        details['model_status_message'] = f'Model file exists, but could not be loaded: {load_error}'
        return details

    class_lookup = {_normalise_label(name) for name in class_names}
    matched_names = active_lookup.intersection(class_lookup)
    unmatched_active = [name for name in active_names if _normalise_label(name) not in class_lookup]
    unmatched_classes = [name for name in class_names if _normalise_label(name) not in active_lookup]
    details['model_matched_item_count'] = len(matched_names)
    details['model_unmatched_active_items'] = unmatched_active[:20]
    details['model_unmatched_classes_preview'] = unmatched_classes[:20]

    # A common failure mode is accidentally loading a base COCO model instead of
    # the fine-tuned grocery model. This message makes that visible in the UI.
    maybe_coco = len(class_names) >= 70 and {'person', 'car', 'dog'}.issubset(class_lookup)
    if maybe_coco:
        details['model_warning'] = True
        details['model_status_message'] = 'The loaded file looks like a base YOLO model, not the trained grocery model. Check models/latest/best.pt and rerun Update Model if needed.'
    elif len(class_names) == 0:
        details['model_warning'] = True
        details['model_status_message'] = 'The loaded model has no readable class names. Check the saved weights.'
    elif len(matched_names) == 0 and active_names:
        details['model_warning'] = True
        details['model_status_message'] = 'The loaded model classes do not match active item names. Detection may run, but cart matching will fail.'
    elif unmatched_active:
        details['model_warning'] = True
        details['model_status_message'] = f'Model loaded, but {len(unmatched_active)} active item(s) are not represented in the model. Run Update Model after item changes.'
    else:
        details['model_warning'] = False
        details['model_status_message'] = f'Using {path.name}: {len(class_names)} class(es), {len(matched_names)}/{len(active_names)} active item(s) matched.'
    return details


def inference_status(db: Session) -> dict[str, Any]:
    conf = _setting_float(db, 'confidence_threshold', settings.yolo_conf_threshold)
    iou = _setting_float(db, 'iou_threshold', settings.yolo_iou_threshold)
    path = active_model_path(db)
    pending_items = db.query(Item).filter(
        Item.deleted_at.is_(None),
        Item.model_status.in_(['pending_training', 'needs_update'])
    ).order_by(Item.item_id).all()
    active_item_count = db.query(Item).filter(Item.deleted_at.is_(None)).count()
    diagnostics = _model_diagnostics(db, path)
    return {
        'model_available': bool(path) and not diagnostics.get('model_warning', False) or bool(path),
        'model_path': str(path) if path else None,
        'confidence_threshold': conf,
        'iou_threshold': iou,
        'stable_detection_seconds': float(settings.yolo_stable_detection_seconds),
        'cooldown_seconds': 3.0,
        'inference_device': 'cpu',
        'active_item_count': int(active_item_count or 0),
        'pending_model_update_count': len(pending_items),
        'pending_model_update_items': [
            {'item_id': int(item.item_id), 'item_name': item.item_name, 'model_status': item.model_status}
            for item in pending_items[:12]
        ],
        'message': 'Inference uses CPU by design. Training remains GPU-prioritized.',
        **diagnostics,
    }
