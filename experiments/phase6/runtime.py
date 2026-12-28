"""One-off, disposable PyTorch overlay. Only the local, hash-pinned CUDA wheel."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

from experiments.marbert_weak.reproduce import CACHE_KEY, WHEEL, verify_wheel
from experiments.marbert_weak.candidates import MARK

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    cache = Path(os.environ["LOCALAPPDATA"]) / "pip/Cache/http-v2"
    source = Path(sys.argv[1]) if sys.argv[1:] else cache.joinpath(*CACHE_KEY[:5], CACHE_KEY+".body")
    target = HERE / ".runtime"
    target.mkdir(exist_ok=False)
    print(MARK, flush=True)
    with tempfile.TemporaryDirectory(prefix="weak-audit-") as tmp:
        wheel = Path(tmp) / WHEEL
        shutil.copyfile(source, wheel)
        verify_wheel(wheel)
        subprocess.run([sys.executable, "-B", "-m", "pip", "install", "--no-index", "--no-deps",
                        "--no-compile", "--target", str(target), str(wheel)], check=True)
