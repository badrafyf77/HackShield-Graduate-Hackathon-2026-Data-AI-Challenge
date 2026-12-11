"""Serve the local React customer portal and send submitted claims to the review queue."""

import argparse
import asyncio
import json
import logging
import shutil
from collections.abc import Callable
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from tempfile import mkdtemp
from threading import Lock
from uuid import UUID

import uvicorn
from PIL import Image
from pypdf import PdfReader
from pypdf.errors import PyPdfError
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import FormData, UploadFile
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from app import demo_runner
from app.claim_examples import EXAMPLES
from vericlaim.agents.image_input import RASTER_FORMATS
from vericlaim.graph import TraceEvent

DIST = demo_runner.ROOT / "frontend/dist"
SAMPLE_PHOTO = demo_runner.ROOT / "data/sample-claim/damage-left-front.jpg"
MAX_FILE = 10 * 1024**2
MAX_FILES = 6
MAX_BODY = 40 * 1024**2
INCIDENT_TYPES = {"collision", "theft", "glass", "mechanical_failure", "other"}
CUSTOMER_CHECKS = {"intake", "form", "document", "image", "fraud", "evidence_gate", "arbitrate", "router"}
EVENT_FORMAT = "application/x-ndjson"
SUBMIT_LOCK = Lock()
LOG = logging.getLogger(__name__)


class ClaimInputError(ValueError):
    def __init__(self, field: str, message: str):
        self.field = field
        super().__init__(message)


def field_value(form: FormData, field: str) -> str:
    value = form.get(field)
    return value.strip() if isinstance(value, str) else ""


def claim_details(form: FormData) -> tuple[dict, dict]:
    try:
        request_id = UUID(field_value(form, "request_id"), version=None)
    except ValueError:
        raise ClaimInputError("", "Refresh the page and try again.") from None
    if request_id.version != 4:
        raise ClaimInputError("", "Refresh the page and try again.")

    policy_id = field_value(form, "policy_id").upper()
    policy = demo_runner.policy("Official cases", policy_id)
    if not policy:
        raise ClaimInputError("policy_id", "We couldn't find that policy. Check the number and try again.")
    try:
        incident_date = date.fromisoformat(field_value(form, "incident_date"))
    except ValueError:
        raise ClaimInputError("incident_date", "Enter the date the incident happened.") from None
    if incident_date > date.today():
        raise ClaimInputError("incident_date", "Enter today’s date or an earlier date.")
    incident_type = field_value(form, "incident_type")
    if incident_type not in INCIDENT_TYPES:
        raise ClaimInputError("incident_type", "Choose what happened.")
    description = field_value(form, "description")
    if not description or len(description) > 1000:
        raise ClaimInputError("description", "Describe what happened in 1,000 characters or fewer.")

    try:
        amount = Decimal(field_value(form, "estimated_amount_eur"))
        if not amount.is_finite() or not 0 <= amount <= 1_000_000 or amount != round(amount, 2):
            raise ValueError
    except (InvalidOperation, ValueError):
        raise ClaimInputError("estimated_amount_eur", "Enter the total from your estimate in euros.") from None

    claim = {
        "claim_id": f"CLM-{request_id.hex.upper()}",
        "policy_id": policy_id,
        "incident": {"date": incident_date.isoformat(), "type": incident_type, "description": description},
        "estimated_amount_eur": float(amount),
        "declared_at": datetime.now(timezone.utc).isoformat(),
    }
    past_claims = field_value(form, "past_claims")
    if past_claims:
        if not past_claims.isascii() or not past_claims.isdecimal() or len(past_claims) > 3:
            raise ClaimInputError("past_claims", "Enter the number of previous claims, or leave it blank.")
        claim["history"] = {"past_claims": int(past_claims)}
    return claim, policy


def checked_file(upload: object, field: str) -> tuple[UploadFile, str]:
    is_photo = field == "photos"
    formats = RASTER_FORMATS if is_photo else {".pdf", ".txt"}
    suffix = Path(upload.filename or "").suffix.lower() if isinstance(upload, UploadFile) else ""
    label = "Each photo must be a JPG, PNG, or WebP file." if is_photo else "Add a PDF or text repair estimate."
    if not isinstance(upload, UploadFile) or suffix not in formats:
        raise ClaimInputError(field, label)
    if not upload.size or upload.size > MAX_FILE:
        raise ClaimInputError(field, "Each file must be between 1 byte and 10 MB.")
    try:
        if is_photo:
            with Image.open(upload.file, formats=[RASTER_FORMATS[suffix]]) as image:
                if image.width * image.height > 30_000_000:
                    raise ValueError("Image too large")
                image.verify()
        elif suffix == ".pdf":
            pdf = PdfReader(upload.file)
            if pdf.is_encrypted or not pdf.pages:
                raise ValueError("Locked or empty PDF")
        elif not upload.file.read().decode("utf-8-sig").strip():
            raise ValueError("Empty estimate")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError, PyPdfError) as error:
        message = "We couldn't open one of your photos. Try a smaller image or a different copy." if is_photo else (
            "We couldn't open your estimate. Try an unlocked PDF or a text file."
        )
        raise ClaimInputError(field, message) from error
    upload.file.seek(0)
    return upload, suffix


def receipt(case: Path) -> dict:
    decision = demo_runner.read_json(case / "decision.json")
    result = {"reference": decision["claim_id"], "status": "in_review"}
    if not decision["needs_human_review"] and decision["decision"] == "covered":
        result.update(status="covered", eligible_amount_eur=decision["eligible_amount_eur"])
    elif not decision["needs_human_review"] and decision["decision"] == "not_covered":
        reasons = {
            "C-02": "The policy excludes mechanical breakdowns that happen without a collision.",
            "ev-form-policy-period": "The incident date falls outside the dates your policy covers.",
            "ev-form-policy-coverage": "Your policy does not include cover for this type of damage.",
        }
        reason = next((message for citation, message in reasons.items() if citation in decision["citations"]), None)
        result.update(status="not_covered", reason=reason)
    return result


def file_claim(form: FormData, on_event: Callable[[TraceEvent], None] = lambda event: None) -> dict:
    claim, policy = claim_details(form)
    photos, estimates = form.getlist("photos"), form.getlist("estimate")
    if not 1 <= len(photos) <= MAX_FILES:
        raise ClaimInputError("photos", "Add between 1 and 6 photos showing the damage.")
    if len(estimates) != 1:
        raise ClaimInputError("estimate", "Add one repair estimate.")
    files = [checked_file(photo, "photos") for photo in photos] + [checked_file(estimates[0], "estimate")]

    work = demo_runner.WORK
    with SUBMIT_LOCK:
        existing = min((work / "runs").glob(f"run-*/{claim['claim_id']}/decision.json"),
                       key=lambda path: path.stat().st_mtime_ns, default=None)
        if existing:
            with (existing.parent / "trace.jsonl").open(encoding="utf-8") as trace:
                for line in trace:
                    on_event(TraceEvent.model_validate_json(line))
            return receipt(existing.parent)

        incoming = work / "inputs"
        incoming.mkdir(parents=True, exist_ok=True)
        folder = Path(mkdtemp(prefix="portal-", dir=incoming))
        try:
            attachments = []
            for index, (upload, suffix) in enumerate(files, start=1):
                name = f"attachment-{index}{suffix}"
                with (folder / name).open("wb") as target:
                    shutil.copyfileobj(upload.file, target)
                attachments.append(name)
            claim["attachments"] = attachments
            (folder / "claims.json").write_text(json.dumps([claim]), encoding="utf-8")
            (folder / "policies.json").write_text(json.dumps([policy]), encoding="utf-8")
            shutil.copyfile(demo_runner.CONTRACT, folder / "contract.md")
            case = demo_runner.execute(folder, live=True, work=work, on_event=on_event)
        except Exception:
            shutil.rmtree(folder)
            raise
        return receipt(case)


async def process_claim(form: FormData, on_event: Callable[[TraceEvent], None]) -> tuple[int, dict]:
    try:
        result = await run_in_threadpool(file_claim, form, on_event)
    except ClaimInputError as error:
        return 422, {"field": error.field, "message": str(error)}
    except Exception:
        LOG.exception("Could not process a portal claim")
        return 500, {"message": "We couldn’t send your claim. Your entries are still here. Try again."}
    finally:
        await form.close()
    return 201, result


def stream_claim(form: FormData) -> StreamingResponse:
    loop = asyncio.get_running_loop()
    events: asyncio.Queue[dict] = asyncio.Queue()

    def on_event(event: TraceEvent) -> None:
        if event.node in CUSTOMER_CHECKS:
            loop.call_soon_threadsafe(events.put_nowait, {"type": "check", "name": event.node})

    async def run() -> None:
        status, data = await process_claim(form, on_event)
        await events.put({"type": "result" if status == 201 else "error", "data": data})

    async def messages():
        # Finish filing even if the browser disconnects. The same request ID can recover the result.
        task = asyncio.create_task(run())
        while True:
            event = await events.get()
            yield json.dumps(event) + "\n"
            if event["type"] != "check":
                await task
                break

    return StreamingResponse(messages(), media_type=EVENT_FORMAT, headers={"Cache-Control": "no-store"})


async def submit_claim(request: Request) -> Response:
    if request.headers.get("sec-fetch-site") == "cross-site":
        return JSONResponse({"message": "Open the claim form and send it from there."}, status_code=403)
    length = request.headers.get("content-length", "")
    if not length.isdecimal() or int(length) > MAX_BODY:
        return JSONResponse({"message": "Your files must total less than 40 MB."}, status_code=413)
    if request.headers.get("content-type", "").split(";", 1)[0] != "multipart/form-data":
        return JSONResponse({"message": "Send your claim from the claim form."}, status_code=415)
    try:
        form = await request.form(max_files=MAX_FILES + 1, max_fields=7, max_part_size=8192)
    except HTTPException:
        return JSONResponse({"message": "Check the number and size of your files and try again."}, status_code=400)
    if EVENT_FORMAT in request.headers.get("accept", ""):
        return stream_claim(form)
    status, data = await process_claim(form, lambda event: None)
    return JSONResponse(data, status_code=status, headers={"Cache-Control": "no-store"})


def sample_photo(request: Request) -> FileResponse:
    return FileResponse(SAMPLE_PHOTO, media_type="image/jpeg")


def claim_examples(request: Request) -> JSONResponse:
    return JSONResponse([example.public_fields(key) for key, example in EXAMPLES.items()])


def sample_estimate(request: Request) -> Response:
    example = EXAMPLES.get(request.path_params["example_id"])
    if example is None:
        raise HTTPException(404)
    return Response(example.estimate(), media_type="text/plain")


app = Starlette(
    routes=[
        Route("/api/claims", submit_claim, methods=["POST"]),
        Route("/api/sample/photo", sample_photo),
        Route("/api/examples", claim_examples),
        Route("/api/examples/{example_id}/estimate", sample_estimate),
        Mount("/", StaticFiles(directory=DIST, html=True, check_dir=False)),
    ],
    middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])],
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    if not (DIST / "index.html").is_file():
        parser.error("Build the portal first with npm --prefix frontend ci and npm --prefix frontend run build.")
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
