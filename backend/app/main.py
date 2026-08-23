from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from backend.app.config import settings
from backend.app.database import initialize_database
from backend.app.routes import health, auth, users, items, transactions, dashboard, model_status, inference

app = FastAPI(title=settings.app_name, version=settings.app_version)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_origin_regex=settings.cors_origin_regex,
    allow_credentials=False,
    allow_methods=['*'],
    allow_headers=['*'],
)

@app.on_event('startup')
def startup():
    initialize_database()

app.include_router(health.router)
app.include_router(auth.router)
app.include_router(users.router)
app.include_router(items.router)
app.include_router(transactions.router)
app.include_router(dashboard.router)
app.include_router(model_status.router)
app.include_router(inference.router)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DIST_DIR = PROJECT_ROOT / 'frontend' / 'dist'



@app.get('/media/{relative_path:path}', include_in_schema=False)
def serve_project_media(relative_path: str):
    """Serve safe project media such as item reference PNG previews.

    File inputs cannot be preloaded by browsers, so the edit modal uses this
    endpoint to show existing uploaded references while keeping replacement
    uploads optional.
    """
    allowed_roots = [
        (settings.project_root / settings.item_ref_dir).resolve(),
        (settings.project_root / settings.synthetic_temp_dir).resolve(),
    ]
    target = (settings.project_root / relative_path).resolve()
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail='Media file not found')
    if not any(root == target or root in target.parents for root in allowed_roots):
        raise HTTPException(status_code=403, detail='Media path is not allowed')
    return FileResponse(target)

@app.get('/api-info')
def api_info():
    return {
        'project': 'SmartyMart-Vision',
                'message': 'Backend is running. React UI is served from the same FastAPI origin when frontend/dist exists.',
        'ui_available': (DIST_DIR / 'index.html').exists(),
    }

if DIST_DIR.exists() and (DIST_DIR / 'index.html').exists():
    app.mount('/assets', StaticFiles(directory=DIST_DIR / 'assets'), name='assets')

    @app.get('/{full_path:path}', include_in_schema=False)
    def serve_react_app(full_path: str):
        target = DIST_DIR / full_path
        if full_path and target.exists() and target.is_file():
            return FileResponse(target)
        return FileResponse(DIST_DIR / 'index.html')
else:
    @app.get('/')
    def root():
        return {
            'project': 'SmartyMart-Vision',
                        'message': 'Backend is running. Build the React frontend first to serve the UI.',
        }
