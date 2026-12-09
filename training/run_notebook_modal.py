"""Execute training/yolo_train.ipynb top to bottom on a Modal GPU (headless, survives closing the laptop).

  # quick end-to-end check (~15-20 min): 1 epoch, separate run name
  python -m modal run training/run_notebook_modal.py --epochs 1 --run-name trial --wait
  # full run: submits and returns; survives network drops and closing the laptop
  python -m modal run --detach training/run_notebook_modal.py --epochs 60 --run-name full

The executed notebook (all outputs + plots) is saved after every cell to the `vericlaim` Volume:
  python -m modal volume ls vericlaim vericlaim/executed
  python -m modal volume get vericlaim vericlaim/executed/<file>.ipynb training/executed/
"""

import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import modal

app = modal.App("vericlaim-yolo-notebook")
vol = modal.Volume.from_name("vericlaim", create_if_missing=True)
MOUNT = "/mnt/vericlaim"  # the notebook's config cell auto-detects volumes mounted under /mnt

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("ultralytics==8.3.40", "numpy<2.4", "kaggle", "pillow", "matplotlib", "papermill", "ipykernel", "six")
    .run_commands("python -m ipykernel install --name python3")
    .add_local_file(Path(__file__).parent / "yolo_train.ipynb", "/root/yolo_train.ipynb")
)


@app.function(image=image, gpu="A100-40GB", volumes={MOUNT: vol},
              secrets=[modal.Secret.from_name("kaggle")], timeout=24 * 3600)
def run_notebook(epochs: int, run_name: str, batch: int):
    out_dir = Path(MOUNT) / "vericlaim" / "executed"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"yolo_train_{run_name}_{datetime.utcnow():%Y%m%d-%H%M}.ipynb"

    stop = threading.Event()

    def committer():  # persist checkpoints + the partially executed notebook every 2 minutes
        while not stop.wait(120):
            vol.commit()

    threading.Thread(target=committer, daemon=True).start()
    try:
        subprocess.run(["papermill", "/root/yolo_train.ipynb", str(out), "-k", "python3", "--log-output",
                        "-p", "EPOCHS", str(epochs), "-p", "RUN_NAME", run_name, "-p", "BATCH", str(batch)],
                       check=True)
    finally:
        stop.set()
        vol.commit()
        print("Executed notebook saved to volume path:", out.relative_to(MOUNT))


@app.local_entrypoint()
def main(epochs: int = 60, run_name: str = "full", batch: int = 32, wait: bool = False):
    if wait:  # stream until done (short trial runs)
        run_notebook.remote(epochs, run_name, batch)
        return
    # Submit and return immediately: with --detach the run no longer depends on this PC's network connection.
    call = run_notebook.spawn(epochs, run_name, batch)
    print("Submitted:", call.object_id, "- follow it on modal.com > Apps > vericlaim-yolo-notebook")
