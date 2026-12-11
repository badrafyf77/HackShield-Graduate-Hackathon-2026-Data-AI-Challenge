"""Run one budget-limited damage segmentation training job on Modal."""

from pathlib import Path
import re
import subprocess
import tarfile
from tempfile import TemporaryDirectory

import modal

MOUNT = "/mnt/vericlaim"
ROOT = Path(MOUNT) / "vericlaim"
app = modal.App("vericlaim-severity-masks")
repo = Path(__file__).resolve().parents[1]
volume = modal.Volume.from_name("vericlaim")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("torch==2.5.1", "torchvision==0.20.1", index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("ultralytics==8.3.40", "numpy==1.26.4", "opencv-python==4.10.0.84")
    .add_local_file(repo / "training/severity_masks.py", "/root/severity_masks.py")
    .add_local_file(repo / "models/yolo/best.pt", "/root/initial.pt")
)


def safe_name(name: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", name):
        raise ValueError("Use 1–80 ASCII letters, numbers, hyphens or underscores.")
    return name


@app.function(image=image, gpu="H100", cpu=(8, 8), memory=(32768, 32768),
              timeout=25 * 60, retries=0, volumes={MOUNT: volume})
def train(dataset_name: str, run_name: str, epochs: int) -> str:
    archive = ROOT / "datasets" / (safe_name(dataset_name) + ".tar")
    output = ROOT / "vision-runs" / safe_name(run_name) / "severity-masks"
    with TemporaryDirectory(prefix="vericlaim-masks-") as folder:
        data = Path(folder) / "data"
        with tarfile.open(archive) as bundle:
            bundle.extractall(data, filter="data")
        try:
            subprocess.run(["python", "/root/severity_masks.py", str(data), str(output),
                            "/root/initial.pt", "--epochs", str(epochs)], check=True)
        finally:
            volume.commit()
    return str(output.relative_to(MOUNT))


@app.local_entrypoint()
def main(dataset_name: str, run_name: str, epochs: int = 24):
    print(train.spawn(dataset_name, run_name, epochs).object_id)
