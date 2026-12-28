# Claims Assistant

Processes insurance claim documents with Amazon Bedrock. It stores claims in S3, extracts structured data, checks the claim against the policy wording (RAG) and writes a cited summary for an adjuster. There is a command line and a small web UI.

See [docs/architecture.md](docs/architecture.md) for the design and model choices.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"
```

This also installs a `claims-assistant` command, equivalent to `python -m claims_assistant`.

## Run offline (free)

With `MOCK_MODE=1`, a regex-based fake model replaces Bedrock and a local `.local_s3/` folder replaces S3. Results show that the app works, not how good a real model is.

```bash
export MOCK_MODE=1
python -m claims_assistant process --all
python -m claims_assistant serve            # http://127.0.0.1:5000
```

## Run on AWS

You need AWS CLI v2 credentials with S3 and Bedrock permissions, and model access for Amazon Nova Micro, Lite and Pro and Titan Text Embeddings V2 (Claude 3 Haiku is optional, for model comparison).

```bash
bash scripts/setup_aws.sh <your-initials> us-east-1   # creates the bucket, overwrites .env
python -m claims_assistant upload                     # sample claims + policies
python -m claims_assistant process --all
```

Settings live in `claims_assistant/config.py` and can be overridden in `.env` (see `.env.example`). You are responsible for any AWS charges, so set a billing alert. `bash scripts/cleanup.sh` deletes the bucket and local caches.

> **PII:** SSNs, IBANs, card numbers, emails and phone numbers are redacted from text claims before a model sees them. PDF and Word files are sent **unredacted**, and their results carry a warning.

## Commands

| Command | What it does |
|---|---|
| `upload [files]` | Upload claim files, or the samples if none are given |
| `list` | List everything in the bucket |
| `process <key>` / `process --all` | Run the pipeline and save results under `results/` in the bucket |
| `search "<query>" --policy <number>` | Search the policy wording |
| `evaluate [--models a,b] [--no-judge]` | Compare models against `sample_data/ground_truth.json`; reports go to `./results/` |
| `serve [--port 5000]` | Start the web UI, with 👍/👎 feedback |

## Layout

```
claims_assistant/
├── config.py      ← settings, overridable by environment or .env
├── cli.py         ← the commands above
├── bedrock/       ← client with backoff, model invoker, prompt templates, offline mock
├── documents/     ← S3 storage, upload and loading
├── policy/        ← policy knowledge base (RAG)
├── claims/        ← the pipeline, output validation, PII redaction
├── evaluation/    ← model comparison, code-quality report
└── web/           ← Flask app
docs/  sample_data/  scripts/  tests/
```

## Tests

```bash
python -m pytest -q      # offline, uses temporary folders
```

The original course version, organised by assignment step, is at the git tag `course-submission`.
