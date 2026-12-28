"""Command line for the claims assistant.

  python -m claims_assistant upload                    # sample claims + policies
  python -m claims_assistant upload my_claim.pdf       # your own claim
  python -m claims_assistant list
  python -m claims_assistant process claims/claim_001_auto_collision.txt
  python -m claims_assistant process --all
  python -m claims_assistant search "leak under sink for weeks" --policy HOME-2024-118902
  python -m claims_assistant evaluate --no-judge
  python -m claims_assistant serve                     # http://127.0.0.1:5000
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from claims_assistant import config
from claims_assistant.documents.loader import upload_claim, upload_samples
from claims_assistant.documents.storage import DocumentStore


def cmd_upload(a: argparse.Namespace) -> None:
    """Upload the given claim files, or the samples if none are given."""
    store = DocumentStore()
    uris = [upload_claim(store, Path(f)) for f in a.files] if a.files else upload_samples(store)
    for uri in uris:
        print("uploaded", uri)


def cmd_list(a: argparse.Namespace) -> None:
    """List everything in the bucket."""
    print("\n".join(DocumentStore().list_keys()))


def cmd_process(a: argparse.Namespace) -> None:
    """Run the pipeline on one claim or all of them and print the results."""
    from claims_assistant.claims.pipeline import ClaimPipeline
    pipe = ClaimPipeline()
    for key in pipe.store.list_keys(config.CLAIMS_PREFIX) if a.all else [a.key]:
        r = pipe.process(key)
        print("=" * 78, f"\n{key}\n" + "=" * 78)
        print("PII redacted:", r["pii_redacted"] or "none")
        print(json.dumps(r["extracted_info"], indent=2))
        print("Extraction validation:", json.dumps(r["extraction_validation"]))
        print("\n" + r["summary"])
        print("\nSummary validation:", json.dumps(r["summary_validation"]))
        print("Metrics:", r["metrics"], "\n")


def cmd_search(a: argparse.Namespace) -> None:
    """Search the policy wording."""
    from claims_assistant.policy.knowledge_base import PolicyKnowledgeBase
    for h in PolicyKnowledgeBase().build(force=a.rebuild).retrieve(a.query, a.policy):
        print(f"{h['score']:.3f}  {h['section']} {h['title']}  ({h['source']})")


def cmd_evaluate(a: argparse.Namespace) -> None:
    """Compare models against the ground truth."""
    from claims_assistant.evaluation.compare_models import run_evaluation
    models = [m.strip() for m in a.models.split(",")] if a.models else config.COMPARE_MODELS
    run_evaluation(models, None if a.no_judge else a.judge_model)


def cmd_serve(a: argparse.Namespace) -> None:
    """Start the web interface."""
    from claims_assistant.web.app import create_app
    create_app().run(debug=False, port=a.port)


def build_parser() -> argparse.ArgumentParser:
    """Define the subcommands."""
    ap = argparse.ArgumentParser(prog="claims-assistant", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    def add(name, fn):
        p = sub.add_parser(name, help=fn.__doc__)
        p.set_defaults(fn=fn)
        return p

    add("upload", cmd_upload).add_argument("files", nargs="*", help="claim files (default: sample_data)")
    add("list", cmd_list)
    which = add("process", cmd_process).add_mutually_exclusive_group(required=True)
    which.add_argument("key", nargs="?", help="e.g. claims/claim_001_auto_collision.txt")
    which.add_argument("--all", action="store_true", help="process every claim in the bucket")
    p = add("search", cmd_search)
    p.add_argument("query")
    p.add_argument("--policy", help="policy number, used to filter by product")
    p.add_argument("--rebuild", action="store_true", help="re-embed the policies")
    p = add("evaluate", cmd_evaluate)
    p.add_argument("--models", help="comma-separated model IDs (default: config.COMPARE_MODELS)")
    p.add_argument("--judge-model", default=config.JUDGE_MODEL)
    p.add_argument("--no-judge", action="store_true", help="skip the LLM-as-a-judge calls")
    add("serve", cmd_serve).add_argument("--port", type=int, default=5000)
    return ap


def main(argv: list[str] | None = None) -> None:
    """Parse the command line and run the chosen command."""
    a = build_parser().parse_args(argv)
    a.fn(a)
