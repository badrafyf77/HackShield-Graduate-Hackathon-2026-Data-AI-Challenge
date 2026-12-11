"""Run the separate vision jobs on Modal using the existing vericlaim Volume."""

from pathlib import Path
import re
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory

import modal

MOUNT = "/mnt/vericlaim"
ROOT = Path(MOUNT) / "vericlaim"
app = modal.App("vericlaim-vision-v2")
volume = modal.Volume.from_name("vericlaim")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("torch==2.5.1", "torchvision==0.20.1", index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("ultralytics==8.3.40", "numpy==1.26.4", "opencv-python==4.10.0.84")
    .add_local_file(Path(__file__).with_name("vision_train.py"), "/root/vision_train.py")
)


def safe_name(value: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", value):
        raise ValueError("Use 1-80 ASCII letters, numbers, hyphens or underscores for dataset and run names.")
    return value


@app.function(image=image, gpu="H100", cpu=(8, 8), memory=(32768, 32768), timeout=55 * 60, retries=0,
              volumes={MOUNT: volume})
def train_vision(task: str, dataset_name: str, run_name: str, epochs: int, batch: int,
                 checkpoint_run: str = "") -> str:
    if task not in ("panel", "severity"):
        raise ValueError("Choose panel or severity.")
    source = ROOT / "datasets" / safe_name(dataset_name)
    out = ROOT / "vision-runs" / safe_name(run_name) / task
    with TemporaryDirectory(prefix="vericlaim-vision-") as folder:
        local = Path(folder) / "dataset"
        if source.is_dir():
            shutil.copytree(source, local)
        else:
            with tarfile.open(source.with_suffix(".tar")) as package:
                package.extractall(local, filter="data")
        command = ["python", "/root/vision_train.py", task, str(local), str(out),
                   "--epochs", str(epochs), "--batch", str(batch)]
        if checkpoint_run:
            weights = ROOT / "vision-runs" / safe_name(checkpoint_run) / task / "fit/weights/best.pt"
            command.extend(["--weights", str(weights)])
        try:
            subprocess.run(command, check=True)
        finally:
            volume.commit()
    return out.relative_to(MOUNT).as_posix()


@app.local_entrypoint()
def main(dataset_name: str, run_name: str, task: str, epochs: int = 50, batch: int = 48, minutes: int = 55,
         checkpoint_run: str = "", severity_dataset_name: str = "", wait: bool = False):
    safe_name(dataset_name)
    safe_name(run_name)
    if task not in ("panel", "severity", "both") or epochs < 1 or batch < 1:
        raise ValueError("Choose panel, severity, or both, and positive epochs and batch size.")
    if not 1 <= minutes <= 55:
        raise ValueError("Set a per-job time limit between 1 and 55 minutes.")
    if checkpoint_run:
        safe_name(checkpoint_run)
    if severity_dataset_name:
        if task != "both":
            raise ValueError("Use --severity-dataset-name only when launching both tasks.")
        safe_name(severity_dataset_name)
    tasks = ("panel", "severity") if task == "both" else (task,)
    job = train_vision.with_options(timeout=minutes * 60)
    datasets = {"panel": dataset_name, "severity": severity_dataset_name or dataset_name}
    calls = [(name, job.spawn(name, datasets[name], run_name, epochs, batch, checkpoint_run)) for name in tasks]
    for name, call in calls:
        print(f"{name}: {call.object_id}")
    if wait:
        for name, call in calls:
            print(f"{name}: {call.get()}")
