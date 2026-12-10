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
VERDICTS = {"pass", "fail", "defer"}


def newest_export() -> Path:
    exports = sorted((ROOT / "results/traces").glob("**/traces.jsonl"), key=lambda path: path.stat().st_mtime)
    if not exports:
        raise SystemExit("No traces.jsonl found. Run `make traces SPLIT=dev` first.")
    return exports[-1]


def latest_labels() -> dict[str, dict]:
    """Labels are append-only; the newest line per claim wins, so past labels stay editable."""
    labels = {}
    if ANNOTATIONS.is_file():
        for line in ANNOTATIONS.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                labels[item["claim_id"]] = item
    return labels


def make_handler(records: list[dict]):
    claim_ids = {record["claim_id"] for record in records}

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
                self._json(records)
            elif self.path == "/api/labels":
                self._json(latest_labels())
            elif self.path.startswith("/image/"):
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
                tags = [str(tag).strip() for tag in body.get("tags", []) if str(tag).strip()]
                label = {"claim_id": str(body["claim_id"]), "run": str(body.get("run", "")), "verdict": body["verdict"],
                         "note": str(body.get("note", ""))[:4000], "tags": tags,
                         "labelled_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            except (ValueError, KeyError, TypeError):
                return self._json({"error": "invalid label"}, 400)
            if label["verdict"] not in VERDICTS or label["claim_id"] not in claim_ids:
                return self._json({"error": "invalid label"}, 400)
            ANNOTATIONS.parent.mkdir(parents=True, exist_ok=True)
            with ANNOTATIONS.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(label) + "\n")
            self._json(label)

        def log_message(self, *_args) -> None:
            pass

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("export", type=Path, nargs="?", help="traces.jsonl written by evals/traces.py")
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()
    export = args.export or newest_export()
    records = [json.loads(line) for line in export.read_text(encoding="utf-8").splitlines() if line.strip()]
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(records))
    print(f"Reviewing {len(records)} claims from {export}\nOpen http://127.0.0.1:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
