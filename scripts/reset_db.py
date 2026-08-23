from pathlib import Path
import subprocess, sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB = PROJECT_ROOT / 'database' / 'smartymart.db'
if DB.exists(): DB.unlink(); print(f'Deleted {DB}')
subprocess.check_call([sys.executable, str(PROJECT_ROOT / 'scripts' / 'init_db.py')])
