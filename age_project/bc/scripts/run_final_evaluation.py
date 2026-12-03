"""Freeze validation winner, then run one final evaluation and create figures."""
import subprocess,sys
from pathlib import Path
BASE=Path(__file__).resolve().parent
for script in ("select_model.py","evaluate_model.py","evaluate_external.py","make_figures.py"):
    print("Running "+script,flush=True)
    subprocess.run([sys.executable,str(BASE/script)],check=True)
