from pathlib import Path
import shutil
from fastapi import UploadFile, HTTPException
from backend.app.config import settings


def validate_png(file: UploadFile):
    if not file.filename or not file.filename.lower().endswith('.png'):
        raise HTTPException(status_code=400, detail='Reference images must be PNG files with transparent backgrounds.')


def item_folder(item_id: int) -> Path:
    folder = settings.project_root / settings.item_ref_dir / f'ITEM{item_id:06d}'
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def save_ref_photos(item_id: int, files: list[UploadFile]) -> list[str]:
    folder = item_folder(item_id)
    paths = []
    for idx, file in enumerate(files, start=1):
        validate_png(file)
        out = folder / f'ref_{idx:02d}.png'
        with out.open('wb') as f:
            shutil.copyfileobj(file.file, f)
        paths.append(str(out.relative_to(settings.project_root)))
    return paths


def delete_item_refs(item_id: int):
    folder = settings.project_root / settings.item_ref_dir / f'ITEM{item_id:06d}'
    if folder.exists():
        shutil.rmtree(folder)
