"""Getting claim documents into storage and reading them back for a model."""
from __future__ import annotations

import re
from pathlib import Path

from claims_assistant import config
from claims_assistant.documents.storage import DocumentStore

ALLOWED = {".txt", ".md", ".pdf", ".docx", ".doc", ".html", ".csv"}


def upload_claim(store: DocumentStore, path: Path) -> str:
    """Upload one claim file to claims/ after checking its type."""
    if path.suffix.lower() not in ALLOWED:
        raise ValueError(f"Unsupported file type {path.suffix}; allowed: {sorted(ALLOWED)}")
    return store.upload_file(path, config.CLAIMS_PREFIX + path.name)


def upload_samples(store: DocumentStore) -> list[str]:
    """Upload every sample claim and policy; return their URIs."""
    claims = sorted((config.SAMPLE_DIR / "claims").glob("*"))
    policies = sorted((config.SAMPLE_DIR / "policies").glob("*"))
    return ([upload_claim(store, f) for f in claims]
            + [store.upload_file(f, config.POLICIES_PREFIX + f.name) for f in policies])


def load_document(store: DocumentStore, key: str) -> tuple[str, dict | None]:
    """Text files are inlined; PDFs/DOCX are sent as a Converse document block
    so the model does the document understanding (layout, tables)."""
    data = store.get_bytes(key)
    ext = Path(key).suffix.lower().lstrip(".")
    if ext in ("txt", "md", "csv", "html"):
        return data.decode("utf-8", errors="replace"), None
    name = re.sub(r"[^A-Za-z0-9\-]", "-", Path(key).stem)[:100]
    return "(see attached document)", {"name": name, "format": ext, "source": {"bytes": data}}
