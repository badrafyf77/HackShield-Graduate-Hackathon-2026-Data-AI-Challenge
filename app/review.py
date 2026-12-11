"""Review UI: one claim per screen, Pass / Fail / Defer labels saved to evals/labels/annotations.jsonl.

    python app/review.py [results/traces/dev/run-xxxx/traces.jsonl] [--port 8501]

Without a path it opens the newest traces.jsonl under results/traces/. Standard library only.
"""

import argparse
import json
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = Path(__file__).with_name("review.html")
ANNOTATIONS = ROOT / "evals/labels/annotations.jsonl"
CITATION_LABELS = ROOT / "evals/judges/labels.jsonl"
VERDICTS = {"pass", "fail", "defer"}


def newest_export() -> Path:
    exports = sorted((ROOT / "results/traces").glob("**/traces.jsonl"), key=lambda path: path.stat().st_mtime)
    if not exports:
        raise SystemExit("No traces.jsonl found. Run `make traces SPLIT=dev` first.")
    return exports[-1]


def latest_labels(path: Path = ANNOTATIONS, id_field: str = "claim_id") -> dict[str, dict]:
    """Labels are append-only; the newest line per claim wins, so past labels stay editable."""
    labels = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                labels[item[id_field]] = item
    return labels


def make_handler(records: list[dict], *, citation_mode: bool = False, annotations: Path | None = None):
    id_field = "pair_id" if citation_mode else "claim_id"
    label_path = annotations or (CITATION_LABELS if citation_mode else ANNOTATIONS)
    view = ([{key: record[key] for key in ("pair_id", "conclusion", "evidence")} for record in records]
            if citation_mode else records)
    record_ids = {record[id_field] for record in view}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, value, status: int = 200) -> None:
            self._send(status, json.dumps(value).encode(), "application/json")

        def do_GET(self) -> None:
            if self.path == "/":
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/claims":
                self._json(view)
            elif self.path == "/api/labels":
                labels = latest_labels(label_path, id_field)
                self._json({key: item for key, item in labels.items() if key in record_ids} if citation_mode else labels)
            elif citation_mode and self.path == "/rubric":
                self._send(200, CITATION_LABELS.with_name("citation_support.md").read_bytes(), "text/plain; charset=utf-8")
            elif not citation_mode and self.path.startswith("/image/"):
                # /image/<record index>/<image number>: only files inside a claim's own result folder.
                try:
                    index, number = (int(part) for part in self.path.split("/")[2:4])
                    path = Path(records[index]["case_dir"]) / f"image-{number}.png"
                except (ValueError, IndexError):
                    return self._send(404, b"", "text/plain")
                if path.is_file():
                    self._send(200, path.read_bytes(), "image/png")
                else:
                    self._send(404, b"", "text/plain")
            else:
                self._send(404, b"", "text/plain")

        def do_POST(self) -> None:
            if self.path != "/api/label":
                return self._send(404, b"", "text/plain")
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                label = {id_field: str(body[id_field]), "verdict": body["verdict"],
                         "note": str(body.get("note", ""))[:4000],
                         "labelled_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
                if citation_mode:
                    label["reviewer_type"] = "review_ui"
                else:
                    label.update(run=str(body.get("run", "")),
                                 tags=[str(tag).strip() for tag in body.get("tags", []) if str(tag).strip()])
            except (ValueError, KeyError, TypeError):
                return self._json({"error": "invalid label"}, 400)
            if not isinstance(label["verdict"], str) or label["verdict"] not in VERDICTS or label[id_field] not in record_ids:
                return self._json({"error": "invalid label"}, 400)
            if citation_mode and label["verdict"] == "defer" and not label["note"].strip():
                return self._json({"error": "Add the question that needs to be resolved before deferring."}, 400)
            label_path.parent.mkdir(parents=True, exist_ok=True)
            with label_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(label) + "\n")
            self._json(label)

        def log_message(self, *_args) -> None:
            pass

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("export", type=Path, nargs="?", help="traces.jsonl written by evals/traces.py")
    parser.add_argument("--citations", type=Path, help="Review citation pairs instead of claim traces.")
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()
    if args.citations and args.export:
        parser.error("Use a trace export or --citations, not both.")
    export = args.citations or args.export or newest_export()
    records = [json.loads(line) for line in export.read_text(encoding="utf-8").splitlines() if line.strip()]
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(records, citation_mode=bool(args.citations)))
    print(f"Reviewing {len(records)} {'citation pairs' if args.citations else 'claims'} from {export}"
          f"\nOpen http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
