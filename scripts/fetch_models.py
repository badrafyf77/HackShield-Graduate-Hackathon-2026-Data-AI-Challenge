"""Download the published YOLO weights and verify them before installation."""

import argparse
import shutil
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
URL = (
    "https://github.com/badrafyf77/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge"
    "/releases/download/vericlaim-yolo-v1/best.pt"
)
SHA256 = "d16b571f40797cfea41b67930c716a54f5b2313b0c3f3a231dfe4913150a456e"


def _digest(path: Path) -> str:
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def fetch(destination: Path) -> bool:
    if destination.is_file() and _digest(destination) == SHA256:
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(dir=destination.parent, prefix=".weights-", delete=False)
    scratch = Path(temporary.name)
    try:
        with temporary, urlopen(URL, timeout=60) as response:
            shutil.copyfileobj(response, temporary)
        actual = _digest(scratch)
        if actual != SHA256:
            raise ValueError(f"YOLO checkpoint SHA-256 mismatch (expected {SHA256}, received {actual}).")
        scratch.replace(destination)
    finally:
        scratch.unlink(missing_ok=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "models/yolo/best.pt")
    args = parser.parse_args()
    try:
        downloaded = fetch(args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Unable to fetch YOLO weights. {error}\n")
    status = "Downloaded and verified" if downloaded else "Already verified"
    print(f"{status} {args.output}")
    print(f"SHA-256 {SHA256}")


if __name__ == "__main__":
    main()
