"""Private dev80 staging and Kaggle CLI orchestration. No credentials in kernel files."""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .prepare import ROOT, STAGE, videos

CLI = ROOT / "kcli/bin/kaggle"
KERNEL = ROOT / "kernel"
OUTPUT = ROOT / "maps"


def metadata(user, root):
    user = (user or "").strip().lower()
    if not re.fullmatch("[a-z0-9_-]+", user):
        raise SystemExit("Set KAGGLE_USER to your Kaggle profile username")
    expected = {vid + ".npz" for _, vid, _ in videos(root)}
    actual = {p.name for p in STAGE.iterdir() if not p.is_symlink() and p.is_file()}
    if actual - {"dataset-metadata.json"} != expected or any(
            p.is_symlink() or not p.is_file() for p in STAGE.iterdir()):
        raise SystemExit("Unexpected/missing staged files. Check .s7/input before uploading.")
    dataset = f"{user}/videoseek-dev80-rgb"
    kernel = f"{user}/videoseek-dev80-dino"
    (STAGE / "dataset-metadata.json").write_text(json.dumps(dict(
        id=dataset, title="Videoseek Dev80 RGB", licenses=[{"name": "unknown"}])))
    KERNEL.mkdir(exist_ok=True)
    shutil.copyfile("tools/s7/extract.py", KERNEL / "extract.py")
    (KERNEL / "kernel-metadata.json").write_text(json.dumps(dict(
        id=kernel, title="Videoseek Dev80 DINO", code_file="extract.py", language="python",
        kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
        dataset_sources=[dataset], competition_sources=[], kernel_sources=[])))
    return dataset, kernel


def wait(resource, name, success):
    for attempt in range(240):
        proc = subprocess.run([CLI, resource, "status", name], text=True, capture_output=True)
        if proc.returncode != 0:
            if attempt < 6:
                print(f"Waiting for Kaggle {resource} to register...", flush=True)
                time.sleep(15)
                continue
            raise SystemExit(proc.stderr.strip() or proc.stdout.strip() or f"Kaggle {resource} status failed")
        result = proc.stdout.strip()
        print(result, flush=True)
        if success in result.lower():
            return
        if re.search("error|cancel|failed", result, re.I):
            raise SystemExit("Kaggle job failed. Inspect the run logs before retrying.")
        time.sleep(30)
    raise SystemExit("Timed out locally. Check Kaggle before resubmitting.")


def main(step, root):
    dataset, kernel = metadata(os.getenv("KAGGLE_USER", ""), root)
    if step == "metadata":
        return
    if step in ("gpu", "upload"):
        subprocess.run([CLI, "datasets", "create", "-p", STAGE], check=True)
    if step in ("gpu", "submit"):
        wait("datasets", dataset, "ready")
        subprocess.run([CLI, "kernels", "push", "-p", KERNEL, "--accelerator", "NvidiaTeslaT4"], check=True)
    if step in ("gpu", "fetch"):
        wait("kernels", kernel, "complete")
        OUTPUT.mkdir(exist_ok=True)
        subprocess.run([CLI, "kernels", "output", kernel, "-p", OUTPUT, "--force",
                        "--file-pattern", r".*\.(json|cls\.npz)$"], check=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
