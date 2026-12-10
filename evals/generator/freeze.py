"""Write or verify the byte-level holdout manifest without loading its cases."""

import argparse
from hashlib import file_digest, sha256
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "splits"


def manifest(directory: Path) -> bytes:
    if not all((directory / filename).is_file() for filename in ("claims.json", "policies.json", "labels.json")):
        raise ValueError("The test split is incomplete.")
    entries = []
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError("The test split contains a symbolic link.")
        if path.is_file():
            with path.open("rb") as file:
                digest = file_digest(file, "sha256").hexdigest()
            entries.append(f"{digest}  {path.relative_to(directory).as_posix()}\n")
    return "".join(entries).encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("freeze", "verify"))
    parser.add_argument("--splits", type=Path, default=DEFAULT)
    args = parser.parse_args()
    path = args.splits / "test.sha256"
    try:
        actual = manifest(args.splits / "test")
        if args.operation == "freeze" and not path.exists():
            with path.open("xb") as file:
                file.write(actual)
        if path.read_bytes() != actual:
            raise ValueError("The frozen holdout differs from the committed manifest.")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Frozen holdout verified: {len(actual.splitlines())} files")
    print(f"Manifest SHA-256: {sha256(actual).hexdigest()}")


if __name__ == "__main__":
    main()
