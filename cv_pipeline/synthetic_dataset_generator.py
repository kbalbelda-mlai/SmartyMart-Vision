from __future__ import annotations

from dataclasses import dataclass, asdict
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any
from types import SimpleNamespace
import csv
import json
import math
import random
import shutil

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageDraw
from sqlalchemy.orm import Session

from backend.app.config import settings
from backend.app.models import Item, TrainingRun, DatasetGenerationRun, DatasetItemAppearanceSummary, DatasetBackgroundUsageSummary
from backend.app.services.log_service import health_log, action_log


@dataclass
class SyntheticGenerationConfig:
    image_size: int = 640
    images_per_item: int = 300
    train_split: float = 0.70
    val_split: float = 0.20
    test_split: float = 0.10
    min_object_gap_px: int = 12
    max_placement_attempts: int = 80
    random_seed: int = 42
    background_probabilities: dict[str, float] | None = None
    scene_type_probabilities: dict[str, float] | None = None
    object_count_distribution: dict[int, float] | None = None
    rotation_degrees: tuple[int, int] = (-25, 25)
    flip_probability: float = 0.25
    brightness_range: tuple[float, float] = (0.75, 1.25)
    contrast_range: tuple[float, float] = (0.85, 1.20)
    noise_probability: float = 0.20
    shadow_probability: float = 0.55

    def __post_init__(self):
        if self.background_probabilities is None:
            self.background_probabilities = {
                "solid_colors": 0.30,
                "patterns": 0.25,
                "real_life": 0.45,
            }
        if self.scene_type_probabilities is None:
            self.scene_type_probabilities = {
                "solo": 0.40,
                "same_item_2_3": 0.20,
                "same_item_4_5": 0.20,
                "mixed_items": 0.20,
            }
        if self.object_count_distribution is None:
            self.object_count_distribution = {
                2: 0.40,
                3: 0.30,
                4: 0.20,
                5: 0.10,
            }


def project_path(path_value: str | Path) -> Path:
    p = Path(path_value)
    if p.is_absolute():
        return p
    return settings.project_root / p


def weighted_choice(options: dict[Any, float]):
    keys = list(options.keys())
    weights = list(options.values())
    return random.choices(keys, weights=weights, k=1)[0]


def safe_clear_dir(path: Path):
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def get_active_items(db: Session) -> list[Item]:
    return db.query(Item).filter(Item.deleted_at.is_(None)).order_by(Item.item_id).all()


def validate_item_references(items: list[Item]) -> list[str]:
    errors = []
    for item in items:
        refs = [item.item_ref_photo1, item.item_ref_photo2, item.item_ref_photo3]
        for idx, ref in enumerate(refs, start=1):
            p = project_path(ref)
            if not p.exists():
                errors.append(f"ITEM{item.item_id:03d} {item.item_name}: ref_{idx:02d} missing at {p}")
            elif p.suffix.lower() != '.png':
                errors.append(f"ITEM{item.item_id:03d} {item.item_name}: ref_{idx:02d} must be PNG, got {p.name}")
            else:
                try:
                    img = Image.open(p).convert('RGBA')
                    if img.getchannel('A').getextrema()[0] == 255:
                        errors.append(f"ITEM{item.item_id:03d} {item.item_name}: ref_{idx:02d} has no transparent pixels / alpha mask may be invalid")
                except Exception as exc:
                    errors.append(f"ITEM{item.item_id:03d} {item.item_name}: ref_{idx:02d} cannot be opened: {exc}")
    return errors


def generate_default_backgrounds(background_root: Path, size: int = 640):
    pools = {
        'solid_colors': 10,
        'patterns': 20,
        'real_life': 40,
    }
    for pool, count in pools.items():
        folder = background_root / pool
        folder.mkdir(parents=True, exist_ok=True)
        existing = [p for p in folder.iterdir() if p.suffix.lower() in ['.jpg', '.jpeg', '.png', '.webp']]
        if len(existing) >= count:
            continue
        for i in range(len(existing) + 1, count + 1):
            img = Image.new('RGB', (size, size), (245, 242, 241))
            draw = ImageDraw.Draw(img)
            if pool == 'solid_colors':
                color = tuple(int(x) for x in np.random.default_rng(i).integers(130, 245, size=3))
                img = Image.new('RGB', (size, size), color)
            elif pool == 'patterns':
                base = tuple(int(x) for x in np.random.default_rng(i).integers(160, 240, size=3))
                accent = tuple(int(x) for x in np.random.default_rng(i + 100).integers(70, 170, size=3))
                img = Image.new('RGB', (size, size), base)
                draw = ImageDraw.Draw(img)
                step = random.choice([24, 32, 40, 48])
                for x in range(-size, size * 2, step):
                    draw.line((x, 0, x + size, size), fill=accent, width=2)
                for y in range(0, size, step * 2):
                    draw.rectangle((0, y, size, y + 3), fill=accent)
            else:
                rng = np.random.default_rng(i + 200)
                arr = rng.integers(120, 240, size=(size, size, 3), dtype=np.uint8)
                img = Image.fromarray(arr).filter(ImageFilter.GaussianBlur(radius=18))
                draw = ImageDraw.Draw(img, 'RGBA')
                for _ in range(18):
                    x0 = rng.integers(0, size)
                    y0 = rng.integers(0, size)
                    w = rng.integers(80, 260)
                    h = rng.integers(40, 180)
                    color = tuple(int(x) for x in rng.integers(40, 220, size=3)) + (80,)
                    draw.rounded_rectangle((x0, y0, min(size, x0+w), min(size, y0+h)), radius=20, fill=color)
            img.save(folder / f'auto_bg_{i:02d}.jpg', quality=90)


def collect_backgrounds(background_root: Path) -> dict[str, list[Path]]:
    """Collect user-provided backgrounds for synthetic generation.

    The generator intentionally does NOT auto-fill the background folders by default.
    Auto-generated backgrounds made it difficult to verify whether the generator was
    using the user's uploaded background images. If you really need a fallback for
    testing, set SMARTYMART_ALLOW_AUTO_BACKGROUNDS=true.
    """
    if settings.synthetic_allow_auto_backgrounds:
        generate_default_backgrounds(background_root)

    result: dict[str, list[Path]] = {}
    missing_pools: list[str] = []
    valid_suffixes = ['.jpg', '.jpeg', '.png', '.webp', '.bmp']
    for pool in ['solid_colors', 'patterns', 'real_life']:
        folder = background_root / pool
        folder.mkdir(parents=True, exist_ok=True)
        files = sorted([p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in valid_suffixes])
        result[pool] = files
        if not files:
            missing_pools.append(pool)

    if missing_pools:
        raise ValueError(
            'Background images are missing for pool(s): ' + ', '.join(missing_pools) +
            f'. Place images under {background_root}/solid_colors, patterns, and real_life.'
        )
    return result




def resolve_synthetic_workers() -> int:
    """Return worker count for synthetic scene generation.

    The compositor is PIL/CPU-bound; CUDA is still used later for YOLO training.
    When CUDA is available and SMARTYMART_SYNTHETIC_PARALLEL_MODE=auto,
    multiple CPU workers prepare synthetic scenes faster while keeping the GPU
    available for the training step.
    """
    mode = str(settings.synthetic_parallel_mode or 'auto').strip().lower()
    configured = max(1, int(settings.synthetic_parallel_workers))
    if mode in {'off', 'false', '0', 'none'}:
        return 1
    if mode in {'on', 'true', '1', 'parallel'}:
        return configured
    # auto: use parallel generation only when CUDA exists. CPU-only runs stay conservative.
    try:
        import torch  # type: ignore
        if torch.cuda.is_available():
            return configured
    except Exception:
        pass
    return 1


def resize_crop_background(path: Path, size: int) -> Image.Image:
    img = Image.open(path).convert('RGB')
    w, h = img.size
    scale = size / min(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    left = (new_w - size) // 2
    top = (new_h - size) // 2
    return img.crop((left, top, left + size, top + size))


def load_reference_png(item: Item) -> Image.Image:
    ref = random.choice([item.item_ref_photo1, item.item_ref_photo2, item.item_ref_photo3])
    return Image.open(project_path(ref)).convert('RGBA')


def trim_transparent(img: Image.Image) -> Image.Image:
    alpha = img.getchannel('A')
    bbox = alpha.getbbox()
    if bbox is None:
        return img
    return img.crop(bbox)


def add_shadow(rgba: Image.Image) -> Image.Image:
    if random.random() > 0.55:
        return rgba
    alpha = rgba.getchannel('A')
    shadow = Image.new('RGBA', rgba.size, (0, 0, 0, 0))
    shadow.putalpha(alpha.filter(ImageFilter.GaussianBlur(radius=random.randint(4, 10))))
    shadow = ImageEnhance.Brightness(shadow).enhance(0.35)
    canvas = Image.new('RGBA', (rgba.width + 24, rgba.height + 24), (0, 0, 0, 0))
    canvas.alpha_composite(shadow, (random.randint(6, 14), random.randint(8, 16)))
    canvas.alpha_composite(rgba, (8, 8))
    return canvas


def transform_object(img: Image.Image, canvas_size: int, scene_type: str, object_count: int, cfg: SyntheticGenerationConfig) -> Image.Image:
    img = trim_transparent(img)
    max_dim = max(img.size)
    if scene_type == 'solo':
        target_max = random.randint(int(canvas_size * 0.38), int(canvas_size * 0.78))
    else:
        upper = max(int(canvas_size * 0.25), int(canvas_size * (0.52 - 0.04 * object_count)))
        target_max = random.randint(int(canvas_size * 0.16), upper)
    scale = target_max / max_dim
    new_size = (max(1, int(img.width * scale)), max(1, int(img.height * scale)))
    img = img.resize(new_size, Image.Resampling.LANCZOS)
    if random.random() < cfg.flip_probability:
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    angle = random.uniform(cfg.rotation_degrees[0], cfg.rotation_degrees[1])
    img = img.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
    img = add_shadow(img)
    return trim_transparent(img)


def bbox_with_gap(bbox: tuple[int, int, int, int], gap: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    return x1 - gap, y1 - gap, x2 + gap, y2 + gap


def boxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return not (ax2 <= bx1 or bx2 <= ax1 or ay2 <= by1 or by2 <= ay1)


def place_object(canvas: Image.Image, obj: Image.Image, existing_boxes: list[tuple[int, int, int, int]], cfg: SyntheticGenerationConfig):
    size = cfg.image_size
    if obj.width >= size or obj.height >= size:
        return None
    for _ in range(cfg.max_placement_attempts):
        x = random.randint(0, size - obj.width)
        y = random.randint(0, size - obj.height)
        bbox = (x, y, x + obj.width, y + obj.height)
        expanded = bbox_with_gap(bbox, cfg.min_object_gap_px)
        if all(not boxes_overlap(expanded, bbox_with_gap(b, cfg.min_object_gap_px)) for b in existing_boxes):
            canvas.alpha_composite(obj, (x, y))
            return bbox
    return None


def yolo_label(class_id: int, bbox: tuple[int, int, int, int], image_size: int) -> str:
    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    bh = y2 - y1
    xc = x1 + bw / 2
    yc = y1 + bh / 2
    return f"{class_id} {xc/image_size:.6f} {yc/image_size:.6f} {bw/image_size:.6f} {bh/image_size:.6f}"


def augment_final_image(img: Image.Image, cfg: SyntheticGenerationConfig) -> Image.Image:
    img = ImageEnhance.Brightness(img).enhance(random.uniform(*cfg.brightness_range))
    img = ImageEnhance.Contrast(img).enhance(random.uniform(*cfg.contrast_range))
    if random.random() < cfg.noise_probability:
        arr = np.array(img).astype(np.int16)
        noise = np.random.normal(0, random.uniform(2, 8), arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)
    return img


def choose_split(cfg: SyntheticGenerationConfig) -> str:
    r = random.random()
    if r < cfg.train_split:
        return 'train'
    if r < cfg.train_split + cfg.val_split:
        return 'val'
    return 'test'


def build_scene_items(main_item: Item, active_items: list[Item], scene_type: str, cfg: SyntheticGenerationConfig) -> list[Item]:
    if scene_type == 'solo':
        return [main_item]

    # Same-item scenes are named explicitly for write-up samples.
    # Legacy scene names are still accepted for backward compatibility.
    if scene_type in ['same_item_2_3', 'same_item_duplicates']:
        total_count = int(weighted_choice({2: 0.55, 3: 0.45}))
        return [main_item] * total_count

    if scene_type in ['same_item_4_5', 'same_item_multiples']:
        total_count = int(weighted_choice({4: 0.55, 5: 0.45}))
        return [main_item] * total_count

    # Mixed item scene: main item is guaranteed. Extra objects are sampled
    # without replacement from the full active pool, which includes the main
    # item. Therefore, the main item can still appear once as an additional
    # sampled object in its own mixed scene, and it can appear as an extra in
    # other items' scenes.
    total_count = int(weighted_choice(cfg.object_count_distribution))
    extra_count = max(0, total_count - 1)
    if extra_count <= 0 or not active_items:
        extras = []
    else:
        extras = random.sample(active_items, k=min(extra_count, len(active_items)))
    return [main_item] + extras


def make_preview_grid(image_paths: list[Path], output_path: Path, sample_size: int = 16):
    if not image_paths:
        return
    sample = random.sample(image_paths, k=min(sample_size, len(image_paths)))
    cols = 4
    rows = math.ceil(len(sample) / cols)
    thumb = 220
    grid = Image.new('RGB', (cols * thumb, rows * thumb), (245, 242, 241))
    for idx, path in enumerate(sample):
        img = Image.open(path).convert('RGB')
        img.thumbnail((thumb - 16, thumb - 16), Image.Resampling.LANCZOS)
        x = (idx % cols) * thumb + (thumb - img.width) // 2
        y = (idx // cols) * thumb + (thumb - img.height) // 2
        grid.paste(img, (x, y))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(output_path)



def safe_filename(value: str, max_len: int = 48) -> str:
    cleaned = ''.join(ch.lower() if ch.isalnum() else '_' for ch in str(value))
    cleaned = '_'.join(part for part in cleaned.split('_') if part)
    return (cleaned or 'sample')[:max_len]


def draw_yolo_overlay(image_path: Path, label_path: Path, output_path: Path, class_names: list[str], image_size: int):
    """Draw YOLO bounding boxes on a copy of a generated image for write-up inspection."""
    img = Image.open(image_path).convert('RGB')
    draw = ImageDraw.Draw(img)
    if label_path.exists():
        for line in label_path.read_text(encoding='utf-8').splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            class_id = int(float(parts[0]))
            xc, yc, bw, bh = [float(v) * image_size for v in parts[1:]]
            x1 = max(0, int(round(xc - bw / 2)))
            y1 = max(0, int(round(yc - bh / 2)))
            x2 = min(image_size - 1, int(round(xc + bw / 2)))
            y2 = min(image_size - 1, int(round(yc + bh / 2)))
            label = class_names[class_id] if 0 <= class_id < len(class_names) else f'class_{class_id}'
            color = (238, 91, 43)
            draw.rectangle((x1, y1, x2, y2), outline=color, width=4)
            label_text = f'{class_id}: {label}'
            tb = draw.textbbox((x1, y1), label_text)
            text_w = tb[2] - tb[0]
            text_h = tb[3] - tb[1]
            draw.rectangle((x1, max(0, y1 - text_h - 8), min(image_size - 1, x1 + text_w + 10), y1), fill=color)
            draw.text((x1 + 5, max(0, y1 - text_h - 5)), label_text, fill=(255, 255, 255))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, quality=94)


def copy_plain_and_overlay_sample(row: dict[str, Any], run_dir: Path, plain_dir: Path, bbox_dir: Path, sample_name: str, class_names: list[str], image_size: int) -> dict[str, str]:
    image_path = run_dir / row['image_rel_path']
    label_path = run_dir / row['label_rel_path']
    plain_path = plain_dir / f'{sample_name}.jpg'
    bbox_path = bbox_dir / f'{sample_name}_bbox.jpg'
    plain_dir.mkdir(parents=True, exist_ok=True)
    bbox_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(image_path, plain_path)
    draw_yolo_overlay(image_path, label_path, bbox_path, class_names, image_size)
    return {
        'source_image': str(image_path.relative_to(run_dir)),
        'source_label': str(label_path.relative_to(run_dir)),
        'plain_image': str(plain_path.relative_to(run_dir)),
        'bbox_image': str(bbox_path.relative_to(run_dir)),
    }


def build_writeup_samples(run_dir: Path, scene_rows: list[dict[str, Any]], active_items: list[Item], class_names: list[str], image_size: int) -> dict[str, Any]:
    """Create write-up friendly example images from the actual generated dataset.

    Output includes:
    - one random solo sample per active item, plain and with overlaid boxes
    - one random sample per scene classification, plain and with overlaid boxes
    """
    sample_root = run_dir / 'writeup_samples'
    safe_clear_dir(sample_root)
    rng = random.Random(20260811)
    manifest_rows: list[dict[str, Any]] = []
    plain_paths: list[Path] = []
    bbox_paths: list[Path] = []

    # 1) One solo sample per item.
    for item in active_items:
        candidates = [r for r in scene_rows if int(r['main_item_id']) == item.item_id and r['scene_type'] == 'solo']
        if not candidates:
            continue
        row = rng.choice(candidates)
        sample_key = f'ITEM{item.item_id:06d}_{safe_filename(item.item_name)}_solo'
        copied = copy_plain_and_overlay_sample(
            row,
            run_dir,
            sample_root / 'per_item_solo' / 'plain',
            sample_root / 'per_item_solo' / 'bbox_overlay',
            sample_key,
            class_names,
            image_size,
        )
        manifest_rows.append({
            'sample_group': 'per_item_solo',
            'sample_key': sample_key,
            'item_id': item.item_id,
            'item_name': item.item_name,
            'scene_type': row['scene_type'],
            'object_count': row['object_count'],
            **copied,
        })
        plain_paths.append(run_dir / copied['plain_image'])
        bbox_paths.append(run_dir / copied['bbox_image'])

    # 2) One sample per scene classification.
    scene_labels = [
        ('solo', 'solo'),
        ('same_item_2_3', 'same_item_2_3'),
        ('same_item_4_5', 'same_item_4_5'),
        ('mixed_items', 'mixed_items'),
    ]
    for scene_type, label in scene_labels:
        candidates = [r for r in scene_rows if r['scene_type'] == scene_type]
        if not candidates:
            continue
        row = rng.choice(candidates)
        sample_key = f'{label}_example'
        copied = copy_plain_and_overlay_sample(
            row,
            run_dir,
            sample_root / 'by_scene_type' / 'plain',
            sample_root / 'by_scene_type' / 'bbox_overlay',
            sample_key,
            class_names,
            image_size,
        )
        manifest_rows.append({
            'sample_group': 'by_scene_type',
            'sample_key': sample_key,
            'item_id': row['main_item_id'],
            'item_name': row['main_item_name'],
            'scene_type': row['scene_type'],
            'object_count': row['object_count'],
            **copied,
        })
        plain_paths.append(run_dir / copied['plain_image'])
        bbox_paths.append(run_dir / copied['bbox_image'])

    manifest_path = sample_root / 'writeup_sample_manifest.csv'
    with open(manifest_path, 'w', newline='', encoding='utf-8') as f:
        fieldnames = ['sample_group', 'sample_key', 'item_id', 'item_name', 'scene_type', 'object_count', 'source_image', 'source_label', 'plain_image', 'bbox_image']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    make_preview_grid(plain_paths, sample_root / 'writeup_preview_grid_plain.png', sample_size=len(plain_paths))
    make_preview_grid(bbox_paths, sample_root / 'writeup_preview_grid_bbox_overlay.png', sample_size=len(bbox_paths))

    summary = {
        'root': str(sample_root),
        'manifest': str(manifest_path),
        'per_item_solo_plain_dir': str(sample_root / 'per_item_solo' / 'plain'),
        'per_item_solo_bbox_dir': str(sample_root / 'per_item_solo' / 'bbox_overlay'),
        'by_scene_type_plain_dir': str(sample_root / 'by_scene_type' / 'plain'),
        'by_scene_type_bbox_dir': str(sample_root / 'by_scene_type' / 'bbox_overlay'),
        'writeup_preview_grid_plain': str(sample_root / 'writeup_preview_grid_plain.png'),
        'writeup_preview_grid_bbox_overlay': str(sample_root / 'writeup_preview_grid_bbox_overlay.png'),
        'sample_count': len(manifest_rows),
        'note': 'These are copied from the actual generated YOLO dataset for write-up inspection only.',
    }
    (sample_root / 'writeup_sample_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


def relative_to_or_str(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)




def copy_dataset_cache_outputs(run_dir: Path, cache_dir: Path, summary: dict[str, Any]) -> dict[str, Any]:
    """Persist the full YOLO dataset to the workspace/local project for resumable training.

    The runtime workspace is fast but may be temporary. This cache is
    intentionally the workspace-persistent so a later app session can resume from last.pt
    without regenerating images.
    """
    safe_clear_dir(cache_dir)
    copied: dict[str, str] = {}
    for folder_name in ['images', 'labels']:
        src = run_dir / folder_name
        dst = cache_dir / folder_name
        if src.exists():
            shutil.copytree(src, dst)
            copied[folder_name] = str(dst)
    for name in ['generation_summary.json', 'generation_log.csv', 'class_mapping.csv', 'item_appearance_summary.csv', 'background_usage_summary.csv', 'sample_preview_grid.png']:
        src = run_dir / name
        if src.exists():
            shutil.copy2(src, cache_dir / name)
            copied[name] = str(cache_dir / name)
    sample_src = run_dir / 'writeup_samples'
    if sample_src.exists():
        shutil.copytree(sample_src, cache_dir / 'writeup_samples')
        copied['writeup_samples'] = str(cache_dir / 'writeup_samples')

    # Rewrite data.yaml so YOLO can train/resume directly from the persistent cache path.
    class_mapping_path = cache_dir / 'class_mapping.csv'
    names: list[str] = []
    if class_mapping_path.exists():
        with class_mapping_path.open('r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            rows = sorted(reader, key=lambda r: int(r['class_id']))
            names = [row['item_name'] for row in rows]
    yaml_text = 'path: ' + str(cache_dir).replace('\\', '/') + '\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n'
    for idx, name in enumerate(names):
        yaml_text += f'  {idx}: "{name}"\n'
    (cache_dir / 'data.yaml').write_text(yaml_text, encoding='utf-8')
    copied['data.yaml'] = str(cache_dir / 'data.yaml')

    cache_summary = dict(summary)
    cache_summary['dataset_cache_dir'] = str(cache_dir)
    cache_summary['training_data_yaml'] = str(cache_dir / 'data.yaml')
    cache_summary['dataset_cache_copied'] = copied
    cache_summary['cache_note'] = 'Full synthetic YOLO dataset cache saved for resumable training.'
    (cache_dir / 'generation_summary.json').write_text(json.dumps(cache_summary, indent=2), encoding='utf-8')
    return copied


def copy_background_cache(background_root: Path, cache_dir: Path) -> dict[str, str]:
    """Copy user-provided backgrounds into a run-specific cache for traceability."""
    copied: dict[str, str] = {}
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    for pool in ['solid_colors', 'patterns', 'real_life']:
        src = background_root / pool
        dst = cache_dir / pool
        if src.exists():
            shutil.copytree(src, dst)
            copied[pool] = str(dst)
    return copied

def copy_synthetic_documentation_outputs(run_dir: Path, docs_dir: Path, summary: dict[str, Any]) -> dict[str, Any]:
    """Copy only lightweight documentation outputs from runtime disk to the workspace/local repo.

    Heavy YOLO images and labels run first on runtime disk; a full the workspace cache is also saved for resumable training.
    """
    safe_clear_dir(docs_dir)
    copied: dict[str, str] = {}
    files_to_copy = [
        'generation_summary.json',
        'generation_log.csv',
        'class_mapping.csv',
        'item_appearance_summary.csv',
        'background_usage_summary.csv',
        'data.yaml',
        'sample_preview_grid.png',
    ]
    for name in files_to_copy:
        src = run_dir / name
        if src.exists():
            dst = docs_dir / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied[name] = str(dst)

    sample_src = run_dir / 'writeup_samples'
    sample_dst = docs_dir / 'writeup_samples'
    if sample_src.exists():
        if sample_dst.exists():
            shutil.rmtree(sample_dst)
        shutil.copytree(sample_src, sample_dst)
        copied['writeup_samples'] = str(sample_dst)

    if settings.synthetic_copy_full_dataset_to_workspace:
        for folder_name in ['images', 'labels']:
            src = run_dir / folder_name
            dst = docs_dir / folder_name
            if src.exists():
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(src, dst)
                copied[folder_name] = str(dst)

    docs_summary = dict(summary)
    docs_summary['latest_dir'] = str(docs_dir)
    docs_summary['documentation_dir'] = str(docs_dir)
    docs_summary['runtime_run_dir'] = str(run_dir)
    docs_summary['runtime_latest_dir'] = str(run_dir.parent / 'latest_run')
    docs_summary['copied_to_workspace'] = copied
    docs_summary['documentation_full_dataset_copy_flag'] = bool(settings.synthetic_copy_full_dataset_to_workspace)
    docs_summary['documentation_note'] = (
        'Heavy synthetic images/labels stay on hosted runtime disk during generation. '
        'Only documentation samples, preview grids, logs, and summaries are copied to the workspace by default.'
    )
    (docs_dir / 'generation_summary.json').write_text(json.dumps(docs_summary, indent=2), encoding='utf-8')
    return copied


def generate_synthetic_dataset(db: Session, actor=None, cfg: SyntheticGenerationConfig | None = None, progress_callback=None) -> dict[str, Any]:
    cfg = cfg or SyntheticGenerationConfig(
        image_size=int(settings.synthetic_image_size),
        images_per_item=int(settings.synthetic_images_per_item),
    )
    random.seed(cfg.random_seed)
    np.random.seed(cfg.random_seed)

    def emit(**kwargs):
        if progress_callback is not None:
            try:
                progress_callback(kwargs)
            except Exception:
                pass

    active_items = get_active_items(db)
    if not active_items:
        raise ValueError('No active items found. Add items before requesting synthetic generation.')

    validation_errors = validate_item_references(active_items)
    if validation_errors:
        raise ValueError('Reference image validation failed: ' + '; '.join(validation_errors[:10]))

    # Detach only the needed item fields before optional threaded generation.
    active_items = [
        SimpleNamespace(
            item_id=item.item_id,
            item_name=item.item_name,
            item_ref_photo1=item.item_ref_photo1,
            item_ref_photo2=item.item_ref_photo2,
            item_ref_photo3=item.item_ref_photo3,
        )
        for item in active_items
    ]

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # Heavy YOLO images and labels go to hosted runtime disk, not the project workspace.
    runtime_base = Path(settings.synthetic_runtime_root) / 'synthetic_temp'
    runtime_base.mkdir(parents=True, exist_ok=True)
    run_dir = runtime_base / f'run_{timestamp}'
    runtime_latest_dir = runtime_base / 'latest_run'

    # Lightweight documentation outputs go to the project folder/the workspace.
    docs_dir = project_path(settings.synthetic_temp_dir) / 'latest_run'

    safe_clear_dir(run_dir)
    safe_clear_dir(runtime_latest_dir)
    safe_clear_dir(docs_dir)

    for split in ['train', 'val', 'test']:
        (run_dir / 'images' / split).mkdir(parents=True, exist_ok=True)
        (run_dir / 'labels' / split).mkdir(parents=True, exist_ok=True)

    background_root = project_path(settings.background_dir)
    background_pools = collect_backgrounds(background_root)
    class_mapping = {item.item_id: idx for idx, item in enumerate(active_items)}
    class_names = [item.item_name for item in active_items]

    total_target_scenes = len(active_items) * cfg.images_per_item
    emit(
        status='running',
        step_index=1,
        step_name='Generating Data',
        current_step_percent=0,
        overall_percent=0,
        current_action=f'Preparing {total_target_scenes} target synthetic scenes on runtime disk.',
        runtime_dir=str(run_dir),
        docs_dir=str(docs_dir),
    )

    training_run = TrainingRun(status='synthetic_generation_running', metrics_json=json.dumps({'config': asdict(cfg)}))
    db.add(training_run)
    db.commit()
    db.refresh(training_run)

    scene_rows: list[dict[str, Any]] = []
    background_usage_counter: Counter[tuple[str, str]] = Counter()
    appearance_counts = {
        item.item_id: {
            'guaranteed_main_scene_count': 0,
            'extra_sampled_appearance_count': 0,
            'actual_total_appearance_count': 0,
        }
        for item in active_items
    }
    generated_images: list[Path] = []
    failed_scenes = 0
    attempted_scenes = 0
    progress_interval = max(1, total_target_scenes // 100)

    def generate_one_scene(task: tuple[int, Any]) -> dict[str, Any]:
        attempt_no, main_item = task
        scene_type = str(weighted_choice(cfg.scene_type_probabilities))
        scene_items = build_scene_items(main_item, active_items, scene_type, cfg)
        background_pool_name = str(weighted_choice(cfg.background_probabilities))
        bg_path = random.choice(background_pools[background_pool_name])
        background_key = relative_to_or_str(bg_path, settings.project_root)
        bg = resize_crop_background(bg_path, cfg.image_size).convert('RGBA')

        boxes: list[tuple[int, int, int, int]] = []
        labels: list[str] = []
        placed_item_ids: list[int] = []

        random.shuffle(scene_items)
        for item in scene_items:
            obj = transform_object(load_reference_png(item), cfg.image_size, scene_type, len(scene_items), cfg)
            bbox = place_object(bg, obj, boxes, cfg)
            if bbox is None:
                continue
            boxes.append(bbox)
            labels.append(yolo_label(class_mapping[item.item_id], bbox, cfg.image_size))
            placed_item_ids.append(item.item_id)

        if main_item.item_id not in placed_item_ids:
            return {
                'ok': False,
                'attempt_no': attempt_no,
                'main_item_id': main_item.item_id,
                'main_item_name': main_item.item_name,
                'scene_type': scene_type,
                'background_pool': background_pool_name,
                'background_file': background_key,
            }

        split = choose_split(cfg)
        image_name = f'synth_{attempt_no:06d}.jpg'
        label_name = f'synth_{attempt_no:06d}.txt'
        out_img = augment_final_image(bg.convert('RGB'), cfg)
        image_path = run_dir / 'images' / split / image_name
        label_path = run_dir / 'labels' / split / label_name
        out_img.save(image_path, quality=92)
        label_path.write_text('\n'.join(labels) + '\n', encoding='utf-8')

        return {
            'ok': True,
            'attempt_no': attempt_no,
            'image_file': image_name,
            'split': split,
            'main_item_id': main_item.item_id,
            'main_item_name': main_item.item_name,
            'scene_type': scene_type,
            'background_pool': background_pool_name,
            'background_file': background_key,
            'object_count': len(placed_item_ids),
            'placed_item_ids': placed_item_ids,
            'label_count': len(labels),
            'image_rel_path': str(image_path.relative_to(run_dir)),
            'label_rel_path': str(label_path.relative_to(run_dir)),
            'image_path': image_path,
        }

    synthetic_workers = resolve_synthetic_workers()

    try:
        tasks: list[tuple[int, Any]] = []
        attempt_no = 0
        for main_item in active_items:
            for _ in range(cfg.images_per_item):
                attempt_no += 1
                tasks.append((attempt_no, main_item))

        emit(
            status='running',
            step_index=1,
            step_name='Generating Data',
            current_step_percent=0,
            overall_percent=0,
            current_action=f'Generating synthetic scenes using {synthetic_workers} worker(s).',
            synthetic_workers=synthetic_workers,
        )

        result_iterable = None
        if synthetic_workers > 1:
            executor = ThreadPoolExecutor(max_workers=synthetic_workers)
            futures = [executor.submit(generate_one_scene, task) for task in tasks]
            result_iterable = as_completed(futures)
        else:
            executor = None
            result_iterable = (generate_one_scene(task) for task in tasks)

        try:
            for future_or_result in result_iterable:
                attempted_scenes += 1
                result = future_or_result.result() if hasattr(future_or_result, 'result') else future_or_result

                background_usage_counter[(result['background_pool'], result['background_file'])] += 1

                if not result.get('ok'):
                    failed_scenes += 1
                else:
                    generated_images.append(result['image_path'])
                    main_item_id = int(result['main_item_id'])
                    appearance_counts[main_item_id]['guaranteed_main_scene_count'] += 1
                    placed_counter = Counter(result['placed_item_ids'])
                    for item_id, count in placed_counter.items():
                        appearance_counts[item_id]['actual_total_appearance_count'] += count
                        if item_id == main_item_id:
                            appearance_counts[item_id]['extra_sampled_appearance_count'] += max(0, count - 1)
                        else:
                            appearance_counts[item_id]['extra_sampled_appearance_count'] += count

                    scene_rows.append({
                        'image_file': result['image_file'],
                        'split': result['split'],
                        'main_item_id': result['main_item_id'],
                        'main_item_name': result['main_item_name'],
                        'scene_type': result['scene_type'],
                        'background_pool': result['background_pool'],
                        'background_file': result['background_file'],
                        'object_count': result['object_count'],
                        'placed_item_ids': '|'.join(map(str, result['placed_item_ids'])),
                        'label_count': result['label_count'],
                        'image_rel_path': result['image_rel_path'],
                        'label_rel_path': result['label_rel_path'],
                    })

                if attempted_scenes % progress_interval == 0 or attempted_scenes == total_target_scenes:
                    pct = round((attempted_scenes / total_target_scenes) * 100, 1)
                    emit(
                        status='running',
                        step_index=1,
                        step_name='Generating Data',
                        current_step_percent=pct,
                        overall_percent=round(pct * 0.25, 2),
                        current_action=f'Generated {len(generated_images)} images; attempted {attempted_scenes}/{total_target_scenes} scenes with {synthetic_workers} worker(s).',
                        generated_images=len(generated_images),
                        attempted_scenes=attempted_scenes,
                        failed_scenes=failed_scenes,
                        synthetic_workers=synthetic_workers,
                    )
        finally:
            if synthetic_workers > 1 and executor is not None:
                executor.shutdown(wait=True, cancel_futures=False)

        emit(
            status='running',
            step_index=1,
            step_name='Generating Data',
            current_step_percent=100,
            overall_percent=25,
            current_action='Creating write-up samples, overlay previews, labels, and generation logs.',
            generated_images=len(generated_images),
            attempted_scenes=attempted_scenes,
            failed_scenes=failed_scenes,
        )

        writeup_samples = build_writeup_samples(run_dir, scene_rows, active_items, class_names, cfg.image_size)

        with open(run_dir / 'generation_log.csv', 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(scene_rows[0].keys()) if scene_rows else ['image_file'])
            writer.writeheader()
            writer.writerows(scene_rows)

        with open(run_dir / 'class_mapping.csv', 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['class_id', 'item_id', 'item_name'])
            writer.writeheader()
            for item in active_items:
                writer.writerow({'class_id': class_mapping[item.item_id], 'item_id': item.item_id, 'item_name': item.item_name})

        with open(run_dir / 'item_appearance_summary.csv', 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['item_id', 'item_name', 'guaranteed_main_scene_count', 'extra_sampled_appearance_count', 'actual_total_appearance_count'])
            writer.writeheader()
            for item in active_items:
                writer.writerow({'item_id': item.item_id, 'item_name': item.item_name, **appearance_counts[item.item_id]})

        with open(run_dir / 'background_usage_summary.csv', 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['background_pool', 'background_file', 'usage_count'])
            writer.writeheader()
            for (pool, file_name), count in sorted(background_usage_counter.items()):
                writer.writerow({'background_pool': pool, 'background_file': file_name, 'usage_count': count})

        yaml_text = 'path: ' + str(run_dir).replace('\\', '/') + '\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n'
        for idx, name in enumerate(class_names):
            yaml_text += f'  {idx}: "{name}"\n'
        (run_dir / 'data.yaml').write_text(yaml_text, encoding='utf-8')

        make_preview_grid(generated_images, run_dir / 'sample_preview_grid.png')

        summary = {
            'workflow_release': 'v0',
            'training_run_id': training_run.training_run_id,
            'generated_at': timestamp,
            'status': 'synthetic_dataset_generated',
            'latest_dir': str(docs_dir),
            'documentation_dir': str(docs_dir),
            'runtime_run_dir': str(run_dir),
            'runtime_latest_dir': str(runtime_latest_dir),
            'active_item_count': len(active_items),
            'images_per_item': cfg.images_per_item,
            'target_guaranteed_scenes': total_target_scenes,
            'attempted_scenes': attempted_scenes,
            'actual_generated_images': len(generated_images),
            'failed_scenes': failed_scenes,
            'image_size': cfg.image_size,
            'synthetic_workers': synthetic_workers,
            'parallel_mode': settings.synthetic_parallel_mode,
            'config': asdict(cfg),
            'outputs': {
                'runtime_dataset': {
                    'root': str(run_dir),
                    'images_dir': str(run_dir / 'images'),
                    'labels_dir': str(run_dir / 'labels'),
                    'data_yaml': str(run_dir / 'data.yaml'),
                },
                'documentation_outputs': {
                    'root': str(docs_dir),
                    'data_yaml': str(docs_dir / 'data.yaml'),
                    'generation_log': str(docs_dir / 'generation_log.csv'),
                    'class_mapping': str(docs_dir / 'class_mapping.csv'),
                    'item_appearance_summary': str(docs_dir / 'item_appearance_summary.csv'),
                    'background_usage_summary': str(docs_dir / 'background_usage_summary.csv'),
                    'sample_preview_grid': str(docs_dir / 'sample_preview_grid.png'),
                    'writeup_samples': str(docs_dir / 'writeup_samples'),
                },
                'writeup_samples_runtime': writeup_samples,
            },
            'note': (
                'The model update workflow generates the synthetic YOLO dataset on hosted runtime disk, copies documentation samples to the workspace and can save a full dataset cache for resumable training. '
                'It uses UI-uploaded item references and user-provided backgrounds only, unless SMARTYMART_ALLOW_AUTO_BACKGROUNDS=true.'
            ),
        }
        (run_dir / 'generation_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

        if runtime_latest_dir.exists():
            shutil.rmtree(runtime_latest_dir)
        shutil.copytree(run_dir, runtime_latest_dir)
        summary['runtime_latest_dir'] = str(runtime_latest_dir)
        (runtime_latest_dir / 'generation_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

        dataset_cache_dir = project_path(settings.synthetic_dataset_cache_dir) / f'run_{training_run.training_run_id:06d}'
        background_cache_dir = project_path(settings.background_cache_dir) / f'run_{training_run.training_run_id:06d}'

        emit(
            status='running',
            step_index=1,
            step_name='Generating Data',
            current_action=f'Saving full synthetic dataset cache to the workspace for resumable training: {dataset_cache_dir}',
            current_step_percent=98,
            overall_percent=24.5,
        )
        dataset_cache = copy_dataset_cache_outputs(runtime_latest_dir, dataset_cache_dir, summary)

        emit(
            status='running',
            step_index=1,
            step_name='Generating Data',
            current_action=f'Saving background cache for this run: {background_cache_dir}',
            current_step_percent=99,
            overall_percent=24.8,
        )
        background_cache = copy_background_cache(background_root, background_cache_dir)
        summary['dataset_cache_dir'] = str(dataset_cache_dir)
        summary['training_data_yaml'] = str(dataset_cache_dir / 'data.yaml')
        summary['background_cache_dir'] = str(background_cache_dir)
        summary['dataset_cache_copied'] = dataset_cache
        summary['background_cache_copied'] = background_cache
        (runtime_latest_dir / 'generation_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

        emit(
            status='running',
            step_index=1,
            step_name='Generating Data',
            current_action='Saving write-up documentation samples and generation logs to the workspace.',
            current_step_percent=99.5,
            overall_percent=24.9,
        )
        copied_docs = copy_synthetic_documentation_outputs(runtime_latest_dir, docs_dir, summary)
        summary['copied_to_workspace'] = copied_docs
        summary['latest_dir'] = str(docs_dir)
        (docs_dir / 'generation_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

        db.add(DatasetGenerationRun(
            training_run_id=training_run.training_run_id,
            generated_images=len(generated_images),
            active_item_count=len(active_items),
            images_per_item=cfg.images_per_item,
            runtime_dataset_path=str(runtime_latest_dir),
            documentation_path=str(docs_dir),
            summary_json=json.dumps(summary),
        ))
        for item in active_items:
            counts = appearance_counts[item.item_id]
            db.add(DatasetItemAppearanceSummary(
                training_run_id=training_run.training_run_id,
                item_id=item.item_id,
                item_name=item.item_name,
                guaranteed_main_scene_count=counts['guaranteed_main_scene_count'],
                extra_sampled_appearance_count=counts['extra_sampled_appearance_count'],
                actual_total_appearance_count=counts['actual_total_appearance_count'],
            ))
        for (pool, file_name), count in sorted(background_usage_counter.items()):
            db.add(DatasetBackgroundUsageSummary(
                training_run_id=training_run.training_run_id,
                background_pool=pool,
                background_file=file_name,
                usage_count=count,
            ))

        training_run.status = 'synthetic_dataset_generated'
        training_run.metrics_json = json.dumps(summary)
        db.commit()

        health_log(db, 'info', f"Synthetic dataset generated on runtime disk: {len(generated_images)} images for {len(active_items)} active items. Documentation copied to the workspace.")
        if actor is not None:
            action_log(db, actor, 'GENERATE_SYNTHETIC_DATASET', 'training_runs', training_run.training_run_id, new_values=summary)

        emit(
            status='running',
            step_index=1,
            step_name='Generating Data',
            current_step_percent=100,
            overall_percent=25,
            current_action='Synthetic data generation completed. Documentation outputs were copied to the workspace.',
            generated_images=len(generated_images),
            attempted_scenes=attempted_scenes,
            failed_scenes=failed_scenes,
            summary=summary,
        )
        return summary

    except Exception as exc:
        training_run.status = 'synthetic_generation_failed'
        training_run.notes = str(exc)
        db.commit()
        emit(
            status='failed',
            step_index=1,
            step_name='Generating Data',
            current_action=f'Synthetic dataset generation failed: {exc}',
            error=str(exc),
        )
        raise
