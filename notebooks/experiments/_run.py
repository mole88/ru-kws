"""Plan research CLI calls without touching datasets unless execution is enabled."""
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def step(worker, *args, execute=False):
    script = ROOT / "scripts" / worker
    if not script.is_file():
        raise FileNotFoundError(script)
    argv = [sys.executable, str(script), *map(str, args)]
    print(shlex.join(["python", f"scripts/{worker}", *map(str, args)]))
    if execute:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
        subprocess.run(argv, cwd=ROOT, env=env, check=True)


def check_inputs(paths, execute=False):
    if not execute:
        print("Preview only. No training, downloads or writes.")
        return
    missing = [str(p) for p in paths if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError("Required input files: " + ", ".join(missing))
