"""Rebuild all tables and figures from the three frozen source files."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    for step in ["prepare.py", "regression.py", "predict.py", "metric_intervals.py", "figures.py",
                 "reference_figures.py"]:
        print(f"Running {step}", flush=True)
        subprocess.run([sys.executable, str(ROOT / "代码" / step)], cwd=ROOT, check=True)
