"""Flask web interface: upload a claim, see the result, rate it.

Uploads are stored in S3 and processed by ClaimPipeline. Feedback is saved to
S3 under feedback/ and to feedback.jsonl in the project root.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

from claims_assistant import config
from claims_assistant.claims.pipeline import ClaimPipeline
from claims_assistant.documents.loader import ALLOWED

FEEDBACK_FILE = config.PROJECT_ROOT / "feedback.jsonl"


def create_app(pipe: ClaimPipeline | None = None) -> Flask:
    """Build the Flask app around one pipeline (created here unless given)."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024  # Converse document limit is 4.5 MB
    pipe = pipe or ClaimPipeline()
    results: dict[str, dict] = {}

    def _run(key: str):
        rid = uuid.uuid4().hex[:10]
        results[rid] = pipe.process(key)
        return redirect(url_for("index", rid=rid))

    @app.get("/")
    def index():
        """Home page: upload form, plus the selected result if any."""
        rid = request.args.get("rid")
        return render_template("index.html", keys=pipe.store.list_keys(config.CLAIMS_PREFIX),
                               r=results.get(rid), rid=rid, thanks=request.args.get("thanks") == "1",
                               mock=config.MOCK_MODE, region=config.BEDROCK_REGION)

    @app.post("/upload")
    def upload():
        """Save an uploaded claim to S3 and process it."""
        f = request.files.get("file")
        name = secure_filename(f.filename) if f else ""
        if not name or Path(name).suffix.lower() not in ALLOWED:
            return f"Unsupported file. Allowed: {sorted(ALLOWED)}", 400
        tmp = config.PROJECT_ROOT / ".uploads" / name
        tmp.parent.mkdir(exist_ok=True)
        f.save(tmp)
        key = config.CLAIMS_PREFIX + name
        pipe.store.upload_file(tmp, key)
        tmp.unlink(missing_ok=True)
        return _run(key)

    @app.post("/process")
    def process_existing():
        """Process a claim that is already in the bucket."""
        return _run(request.form["key"])

    @app.post("/feedback/<rid>")
    def feedback(rid):
        """Store a thumbs-up/down rating with the model IDs and prompt versions."""
        r = results.get(rid, {})
        entry = {
            "id": rid,
            "at": datetime.now(timezone.utc).isoformat(),
            "document": r.get("document"),
            "models": r.get("models"),
            "prompt_versions": r.get("prompt_versions"),
            "rating": request.form.get("rating"),
            "comment": request.form.get("comment", "")[:1000],
        }
        with FEEDBACK_FILE.open("a") as fh:
            fh.write(json.dumps(entry) + "\n")
        pipe.store.put_json(f"{config.FEEDBACK_PREFIX}{rid}.json", entry)
        return redirect(url_for("index", rid=rid, thanks=1))

    return app
