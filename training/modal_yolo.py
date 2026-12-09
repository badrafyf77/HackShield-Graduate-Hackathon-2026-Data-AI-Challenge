"""M1: train a YOLO-seg damage segmenter on VehiDE using Modal.

One-time setup (local):
  pip install modal kaggle && modal setup
  modal secret create kaggle KAGGLE_USERNAME=<user> KAGGLE_KEY=<key>   # from kaggle.com > Settings > API

Steps:
  modal run training/modal_yolo.py::download            # VehiDE -> Volume (CPU, once)
  modal run training/modal_yolo.py::inspect             # print annotation format + label counts
  modal run training/modal_yolo.py::train --epochs 1 --fraction 0.05 --name smoke
  modal run --detach training/modal_yolo.py::train --epochs 60 --name full   # keeps running after you close the laptop
  modal run training/modal_yolo.py::evaluate --name full                     # metrics on OUR test split (= VehiDE Val)
  modal volume get vericlaim-runs full/weights/best.pt models/                # fetch weights locally (never commit)
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import modal

app = modal.App("vericlaim-yolo")

data_vol = modal.Volume.from_name("vericlaim-vehide", create_if_missing=True)
runs_vol = modal.Volume.from_name("vericlaim-runs", create_if_missing=True)
DATA, RUNS = Path("/data"), Path("/runs")
RAW = DATA / "raw"
LOCAL_RAW, LOCAL_YOLO = Path("/tmp/vehide_raw"), Path("/tmp/vehide_yolo")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "unzip")
    .pip_install("ultralytics==8.3.40", "kaggle", "pillow")
    .add_local_file(Path(__file__).parent / "vehide_to_yolo.py", "/root/vehide_to_yolo.py")
)

KAGGLE_DATASET = "hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection"


@app.function(image=image, volumes={DATA: data_vol}, secrets=[modal.Secret.from_name("kaggle")], timeout=3600)
def download():
    if RAW.exists() and any(RAW.iterdir()):
        print("VehiDE already in volume:", RAW)
        return
    RAW.mkdir(parents=True, exist_ok=True)
    subprocess.run(["kaggle", "datasets", "download", "-d", KAGGLE_DATASET, "-p", str(RAW), "--unzip"], check=True)
    data_vol.commit()
    print(subprocess.run(["du", "-sh", str(RAW)], capture_output=True, text=True).stdout)


@app.function(image=image, volumes={DATA: data_vol}, timeout=1800)
def inspect():
    import vehide_to_yolo

    vehide_to_yolo.inspect(RAW)


def _prepare_local() -> dict:
    """Copy raw data to local SSD (fast dataloading) and convert there. Deterministic (fixed seed)."""
    import vehide_to_yolo

    if not LOCAL_RAW.exists():
        shutil.copytree(RAW, LOCAL_RAW)
    return vehide_to_yolo.convert(LOCAL_RAW, LOCAL_YOLO)


@app.function(image=image, gpu="A100-40GB", volumes={DATA: data_vol, RUNS: runs_vol}, timeout=20 * 3600)
def train(epochs: int = 60, name: str = "full", model: str = "yolo11s-seg.pt", imgsz: int = 640,
          batch: int = 32, fraction: float = 1.0, patience: int = 15):
    from ultralytics import YOLO

    summary = _prepare_local()
    print(json.dumps(summary, indent=1))
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(LOCAL_YOLO / "split_manifest.json", out / "split_manifest.json")

    last = out / "weights" / "last.pt"
    yolo = YOLO(str(last) if last.exists() else model)
    # Persist checkpoints after every epoch so a timeout or crash loses at most one epoch.
    yolo.add_callback("on_fit_epoch_end", lambda _trainer: runs_vol.commit())
    if last.exists():
        print("Resuming from", last)
        yolo.train(resume=True)
    else:
        yolo.train(data=str(LOCAL_YOLO / "data.yaml"), epochs=epochs, imgsz=imgsz, batch=batch, fraction=fraction,
                   patience=patience, workers=8, seed=42, deterministic=True, project=str(RUNS), name=name,
                   exist_ok=True, plots=True)
    runs_vol.commit()


@app.function(image=image, gpu="A10G", volumes={DATA: data_vol, RUNS: runs_vol}, timeout=2 * 3600)
def evaluate(name: str = "full", imgsz: int = 640):
    """Report on OUR test split (VehiDE official Val), which was never used for training or model selection."""
    from ultralytics import YOLO

    _prepare_local()
    yolo = YOLO(str(RUNS / name / "weights" / "best.pt"))
    m = yolo.val(data=str(LOCAL_YOLO / "data.yaml"), split="test", imgsz=imgsz, project=str(RUNS / name),
                 name="test_eval", exist_ok=True, plots=True)
    names = m.names
    result = {
        "split": "test (VehiDE official Val, never trained on)",
        "mask": {"mAP50": m.seg.map50, "mAP50-95": m.seg.map},
        "box": {"mAP50": m.box.map50, "mAP50-95": m.box.map},
        "per_class_mask_mAP50-95": {names[int(c)]: float(v) for c, v in zip(m.seg.ap_class_index, m.seg.maps[m.seg.ap_class_index])},
        "speed_ms_per_image": m.speed,
    }
    (RUNS / name / "test_metrics.json").write_text(json.dumps(result, indent=1))
    runs_vol.commit()
    print(json.dumps(result, indent=1))
    return result
