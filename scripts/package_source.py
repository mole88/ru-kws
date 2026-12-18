"""Package the public, version-controlled source; never include private working files."""
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist" / "ru-kws-source.zip"

if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    subprocess.run(["git", "archive", "--format=zip", "--prefix=ru-kws/",
                    "--output", str(OUT), "HEAD"], cwd=ROOT, check=True)
    with zipfile.ZipFile(OUT) as archive:
        if archive.testzip() is not None or "ru-kws/src/ru_kws/train.py" not in archive.namelist():
            raise RuntimeError("Archive verification failed")
    print(f"{OUT} ({OUT.stat().st_size:,} bytes)")
