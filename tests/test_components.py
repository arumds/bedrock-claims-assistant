"""Offline unit tests:  python -m pytest -q"""
import pytest

from claims_assistant.bedrock.prompt_manager import PromptTemplateManager
from claims_assistant.claims.validator import ContentValidator

v = ContentValidator()


def test_prompt_render_and_missing_vars():
    """Templates render, and missing variables or names raise errors."""
    pm = PromptTemplateManager()
    system, user, t = pm.render("extract_info", document_text="hello")
    assert "hello" in user and t.temperature == 0.0
    with pytest.raises(ValueError):
        pm.render("generate_summary", extracted_info="{}")
    with pytest.raises(ValueError):
        pm.get("nope")


def test_parse_fenced_json():
    """JSON inside ``` fences and prose is parsed."""
    assert v.parse_json_output('Here you go:\n```json\n{"a": 1}\n```')["a"] == 1


def test_valid_extraction_coerces_amount():
    """A currency string amount is coerced to a number."""
    r = v.validate_extraction('{"claimant_name":"A B","policy_number":"AUTO-2025-000001",'
                              '"incident_date":"2026-01-01","claim_amount":"€1,000.00",'
                              '"incident_description":"x"}')
    assert r.valid and r.data["claim_amount"] == 1000.0


def test_invalid_extraction():
    """Future dates and negative amounts are rejected."""
    r = v.validate_extraction('{"claimant_name":"A","policy_number":"X","incident_date":"2999-01-01",'
                              '"claim_amount":-1,"incident_description":"x"}')
    assert not r.valid
    assert any("future" in e for e in r.errors) and any("positive" in e for e in r.errors)


def test_hallucination_warning():
    """Values not in the source document raise a warning."""
    r = v.validate_extraction({"claimant_name": "Ghost", "policy_number": "AUTO-2025-000001",
                               "incident_date": "2026-01-01", "claim_amount": 5,
                               "incident_description": "x"}, source_text="Policy AUTO-2025-000001")
    assert any("Ghost" in w for w in r.warnings)


def test_redaction():
    """SSN, IBAN and e-mail are masked."""
    text, counts = v.redact_pii("ID 123-45-6789 IBAN FI21 1234 5600 0007 85 mail x@y.com")
    assert "6789" not in text and "5600" not in text and "x@y.com" not in text
    assert counts == {"ssn": 1, "iban": 1, "email": 1}


def test_pipeline_end_to_end_mock():
    """The full pipeline runs offline and redacts PII."""
    from claims_assistant.claims.pipeline import ClaimPipeline
    from claims_assistant.cli import main
    main(["upload"])
    r = ClaimPipeline().process("claims/claim_002_home_water_damage.txt", save=False)
    assert r["extracted_info"]["policy_number"] == "HOME-2024-118902"
    assert r["pii_redacted"].get("ssn") == 1
    assert any("Section 2." in s for s in r["policy_sections_used"])


def test_evaluation_scoring():
    """Evaluation scoring: field matching, verdict parsing, key-fact recall, retrieval recall."""
    from claims_assistant.evaluation.compare_models import (field_correct, key_fact_recall,
                                                            retrieval_recall, verdict_of)
    assert field_correct("claim_amount", "3060", 3060.0)
    assert field_correct("claimant_name", "maria virtanen ", "Maria Virtanen")
    assert not field_correct("incident_date", None, "2026-03-03")
    assert verdict_of("**Coverage assessment:** Likely not covered - see [Section 2.2]") == "likely not covered"
    assert verdict_of("**Coverage assessment:** Likely covered") == "likely covered"
    facts = [{"fact": "A", "any_of": ["gradual"]}, {"fact": "B", "any_of": ["2,500"]}]
    assert key_fact_recall("Gradual leak excluded", facts) == (0.5, ["B"])
    r = {"policy_sections_used": ["[Section 2.1] x", "[Section 2.2] y"]}
    assert retrieval_recall(r, ["2.1", "2.2", "2.3", "2.5"]) == 0.5


def test_web_app_process_and_feedback(tmp_path, monkeypatch):
    """The web app processes a claim, shows the result and stores feedback."""
    from claims_assistant.web import app as web
    monkeypatch.setattr(web, "FEEDBACK_FILE", tmp_path / "feedback.jsonl")
    client = web.create_app().test_client()
    page = client.post("/process", data={"key": "claims/claim_001_auto_collision.txt"}, follow_redirects=True)
    assert page.status_code == 200 and b"AUTO-2025-004417" in page.data
    rid = page.request.args["rid"]
    assert b"feedback saved" in client.post(f"/feedback/{rid}", data={"rating": "up"}, follow_redirects=True).data
    assert '"rating": "up"' in (tmp_path / "feedback.jsonl").read_text()


class FakeBedrock:
    """Records Converse requests and replies with a fixed extraction."""
    def __init__(self):
        self.requests = []

    def converse(self, **kwargs):
        """Return a valid extraction for every request."""
        self.requests.append(kwargs)
        text = ('{"claimant_name": "Maria Virtanen", "policy_number": "AUTO-2025-004417", "claim_type": "auto", '
                '"incident_date": "2026-09-14", "claim_amount": 3060, "incident_description": "Rear-ended"}')
        return {"output": {"message": {"content": [{"text": text}]}}, "usage": {}, "stopReason": "end_turn"}


def test_pdf_claim_reaches_the_model_and_warns_about_pii(tmp_path):
    """A PDF is attached with its real format and bytes, and the result says it was not redacted."""
    from claims_assistant.bedrock.model_invoker import ModelInvoker
    from claims_assistant.claims.pipeline import ClaimPipeline
    from claims_assistant.documents.loader import upload_claim
    pdf = tmp_path / "my_claim.pdf"
    pdf.write_bytes(b"%PDF-1.4 test")
    invoker = ModelInvoker(mock=False)
    invoker._client = FakeBedrock()
    pipe = ClaimPipeline(invoker=invoker)
    upload_claim(pipe.store, pdf)
    r = pipe.process("claims/my_claim.pdf", save=False)
    content = invoker._client.requests[0]["messages"][0]["content"]
    assert content[0]["document"] == {"name": "my-claim", "format": "pdf", "source": {"bytes": b"%PDF-1.4 test"}}
    warnings = r["extraction_validation"]["warnings"]
    assert any("not redacted" in w for w in warnings)
    assert not any("hallucination" in w for w in warnings)
