"""Tests run offline and in a temporary folder, never against your bucket or .local_s3."""
import os

os.environ["MOCK_MODE"] = "1"

import pytest  # noqa: E402

from claims_assistant import config  # noqa: E402
from claims_assistant.policy import knowledge_base  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_storage(tmp_path, monkeypatch):
    """Give each test its own storage folder and policy index."""
    monkeypatch.setattr(config, "LOCAL_STORE_DIR", tmp_path / "s3")
    monkeypatch.setattr(knowledge_base, "INDEX_FILE", tmp_path / "index.json")
