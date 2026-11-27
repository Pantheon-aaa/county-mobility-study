"""One-command reproduction entry point for the refined county mobility study."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SCRIPTS = [
    "prepare.py",
    "regression.py",
    "predict.py",
    "metric_intervals.py",
    "figures.py",
]


def main():
    for script in SCRIPTS:
        print(f"=== Running {script} ===", flush=True)
        subprocess.run([sys.executable, str(ROOT / "代码" / script)], check=True)
    print("=== All refined results and figures rebuilt successfully. ===")


if __name__ == "__main__":
    main()
