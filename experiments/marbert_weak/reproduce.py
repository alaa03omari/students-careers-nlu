"""Offline reproduction using a disposable CUDA installation, leaving .venv untouched."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from .candidates import HERE, MARK, ROOT

WHEEL = "torch-2.9.1+cu128-cp314-cp314-win_amd64.whl"
SHA256 = "7bcd40cbffac475b478d6ce812f03da84e9a4894956efb89c3b7bcca5dbd4f91"
CACHE_KEY = "696193e45a225b42c44f19fcf1faba3fa27d2e6e9f2b784235510a36"


def verify_wheel(source):
    with source.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected CUDA wheel")


def main():
    parser = argparse.ArgumentParser(description=MARK)
    parser.add_argument("--wheel", type=Path, help="Optional path to the identical local PyTorch wheel")
    args = parser.parse_args()
    cache = Path(os.environ["LOCALAPPDATA"]) / "pip/Cache/http-v2"
    source = args.wheel or cache.joinpath(*CACHE_KEY[:5], CACHE_KEY+".body")
    if not source.is_file():
        parser.error("Pass --wheel with a local copy of " + WHEEL)
    print(MARK, flush=True)
    with tempfile.TemporaryDirectory(prefix="scnlu-marbert-weak-") as folder:
        wheel = Path(folder) / WHEEL
        shutil.copyfile(source, wheel)
        verify_wheel(wheel)
        lib = Path(folder) / "lib"
        cmd = [sys.executable, "-B", "-u", "-m"]
        subprocess.run(cmd+["pip","install","--no-index","--no-deps","--no-compile","--target",str(lib),str(wheel)],
                       cwd=ROOT, check=True)
        env = dict(os.environ, PYTHONPATH=str(lib), HF_HUB_OFFLINE="1", PYTHONUTF8="1",
                   CUBLAS_WORKSPACE_CONFIG=":4096:8")
        runs = HERE / "runs"
        before = set(runs.glob("experimental_*"))
        subprocess.run(cmd+["experiments.marbert_weak.train"], cwd=ROOT, env=env, check=True)
        run, = set(runs.glob("experimental_*")) - before
        subprocess.run(cmd+["experiments.marbert_weak.evaluate", run.name], cwd=ROOT, env=env, check=True)
        subprocess.run(cmd+["experiments.marbert_weak.report", run.name], cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
