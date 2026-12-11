"""Write or verify the byte-level holdout manifest without loading its cases."""

import argparse
from hashlib import file_digest, sha256
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "splits"
NAMED_HOLDOUTS = ("test", "photo-test", "fresh-photo-holdout")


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
    parser.add_argument("--split", choices=NAMED_HOLDOUTS,
                        help="Freeze or verify one holdout. Without it, verify checks every holdout that has a manifest.")
    args = parser.parse_args()
    if args.operation == "freeze" and not args.split:
        parser.error("freeze needs --split.")
    names = [args.split] if args.split else [
        name for name in NAMED_HOLDOUTS if name == "test" or (
            (args.splits / f"{name}.sha256").exists()
            and (name == "photo-test" or (args.splits / name).is_dir()))]
    for name in names:
        path = args.splits / f"{name}.sha256"
        try:
            actual = manifest(args.splits / name)
            if args.operation == "freeze" and not path.exists():
                with path.open("xb") as file:
                    file.write(actual)
            if path.read_bytes() != actual:
                raise ValueError(f"The frozen {name} split differs from the committed manifest.")
        except (OSError, ValueError) as error:
            parser.exit(1, f"{error}\n")
        print(f"Frozen {name} verified: {len(actual.splitlines())} files")
        print(f"Manifest SHA-256: {sha256(actual).hexdigest()}")


if __name__ == "__main__":
    main()
