"""Download a Kaggle dataset into the `vericlaim` Volume using the `kaggle` Modal secret (CPU only).

  python -m modal run training/modal_fetch.py --dataset shivamb/vehicle-claim-fraud-detection --dest fraud
  python -m modal volume get vericlaim vericlaim/datasets/fraud data/fraud
"""

import subprocess
from pathlib import Path

import modal

app = modal.App("vericlaim-fetch")
vol = modal.Volume.from_name("vericlaim", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.11").pip_install("kaggle", "six")


@app.function(image=image, volumes={"/mnt/vericlaim": vol}, secrets=[modal.Secret.from_name("kaggle")], timeout=1800)
def fetch(dataset: str, dest: str):
    out = Path("/mnt/vericlaim/vericlaim/datasets") / dest
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["kaggle", "datasets", "download", "-d", dataset, "-p", str(out), "--unzip"], check=True)
    vol.commit()
    return sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())


@app.local_entrypoint()
def main(dataset: str, dest: str):
    print(fetch.remote(dataset, dest))
