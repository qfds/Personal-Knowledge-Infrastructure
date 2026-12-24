# KnowBase Infrastructure

KnowBase is a self-hosted personal knowledge base: it ingests your own
documents, indexes them locally (PostgreSQL + Qdrant), and answers questions
with traceable evidence citations instead of unsupported generation.

**Version 2.0** — see `VERSION`, `CHANGELOG.md` and `RELEASE-v2.0.md`.

## Version history

| Version | Date | Commit | Notes |
|---|---|---|---|
| **2.0** (current, `main`) | 2026-12-24 | [`815e82b`](https://github.com/qfds/Personal-Knowledge-Infrastructure/commit/815e82bfdc0864991f65d667fe545da97a3227aa) | Sanitized code-only release: no data, no model configuration, no keys. |
| **1.0** (first public upload) | 2026-12-17 | [`40ab906`](https://github.com/qfds/Personal-Knowledge-Infrastructure/commit/40ab906829c9fb85d7afdccc15b974c551dd425e) | Final state of the first upload. Note: its commit title says "KnowBase V2" — that was an internal working name at the time and is **not** version 2.0 above. |

To browse or download version 1.0, open its commit link above and use
**Browse files** / **Code → Download ZIP** at that commit. Version 2.0 is
the current `main` branch.

> This repository contains **code only**: no documents, no database or
> vector data, no model-provider configuration, endpoints or API keys.
> All configuration templates ship with empty/placeholder values; fill in
> your own locally and never commit a filled-in copy.

## Documentation

- **User manual （用户手册）**: [`docs/user-manual.html`](docs/user-manual.html)
  — a single self-contained HTML file (screenshots embedded, all example
  data is synthetic). Download it and open in a browser; print to PDF if
  you need a PDF copy.

## Features

- **Ingest**: PDF / Word / Excel / PowerPoint (including legacy
  `.doc`/`.xls`/`.ppt`), email (`.eml`/`.msg`, attachments recursed),
  text formats, and scanned images/PDFs via OCR. Bulk import with retry
  backoff, resume, and QA priority; offline-embedding import by text hash.
- **Retrieval & QA**: hybrid dense (BGE-M3) + BM25 retrieval with
  cross-encoder reranking; quick search (no LLM) and deep QA modes;
  verbatim citation verification and fact grading
  (direct / derived / inference / unconfirmed); honest partial answers
  and abstention when evidence is insufficient.
- **Evidence trust**: PII redaction before any cloud call, sensitivity
  levels (L1/L2/L3) gating what may leave the machine, full query traces.
- **Retrieval-scheme evolution**: user-defined and model-suggested
  candidate parameter sets, trial use with rating comparison, gated
  baseline promotion and rollback. Query-time parameters only — no
  re-embedding.
- **Association discovery**: read-only "possibly related, unverified"
  candidates; never written into the formal knowledge layer.
- **System management**: independent backup (choosable location,
  SHA-256 manifest), restore (including manually specified backup
  packages) and reset.
- **Model providers**: add your own OpenAI-compatible providers in
  Settings, with presets (DeepSeek / NVIDIA NIM / Azure / Google AI
  Studio / local model such as Ollama). The cloud-egress toggle follows
  what is configured: with a local model it can be switched off
  (local-only answering); cloud-only setups lock it on; with no model
  at all, deep QA is disabled and only quick search remains. Mock is a
  test-only fake model, folded under Advanced / test.
- **Retrieval cache**: repeating the same question under the same
  retrieval scheme and corpus reuses the previous evidence set; any
  scheme, corpus, filter or security-policy change re-retrieves.
- **UI**: overview / QA / documents / tasks / history analysis /
  scheme evolution / settings; Chinese/English toggle; desktop, tablet
  and phone layouts. The Web UI is served by the API on port 8000.

## Architecture

```
frontend/index.html        single-file zero-dependency Web UI
backend/app/               FastAPI backend
  parsers/                 document parsers + OCR
  retrieval/               embedder, hybrid search, reranker, traces
  db/store.py              PostgreSQL access layer
  evolution.py             retrieval-scheme candidates/trials/baseline
  system_admin.py          backup / restore / reset
backend/db/                schema + migrations
config/project.yaml        project/source-root configuration template
backend/config/models.yaml model configuration template (empty values)
deploy/                    Docker Compose (PostgreSQL + Qdrant) + scripts
scripts/                   inventory and index utilities
tests/                     test suite (synthetic fixtures only)
```

Retrieval runs entirely against the local database and vector index;
once a document is ingested, moving or deleting the source file does
not affect search.

## Quick start

Requirements: Windows with WSL2 (or Linux), Docker, Python 3.11+.

1. Copy `deploy/.env.example` to `deploy/.env` and set a local
   PostgreSQL password.
2. Start the data services: `deploy/start_services.sh`
   (PostgreSQL on `127.0.0.1:5432`, Qdrant on `127.0.0.1:6333`).
3. Install backend dependencies: `pip install -r backend/requirements.txt`
4. Start everything: `start_all.bat` (Windows) — API on port 8000,
   Web UI served by the API itself on `http://127.0.0.1:8000`
   (single port; no separate static server).
5. Open the settings page and configure your own OpenAI-compatible
   model endpoint, model name and API key. The shipped template
   defaults to an offline mock provider; no endpoint or key is bundled.
6. Point the document scanner at your archive folder and ingest.

## Configuration

- `config/project.yaml` — source roots and allowed web origins
  (localhost by default; add your own LAN address if needed).
- `backend/config/models.yaml` — LLM provider, embedding/reranker and
  retrieval parameters. **Template only** in this repository.
- `deploy/.env` — local service secrets. Never commit it
  (see `.gitignore`).

## Security notes

- API token authentication and an exact-origin allowlist.
- Sensitivity levels decide which document fragments may be sent to a
  cloud model; PII is redacted before sending.
- Backups contain your data and configuration — store them somewhere
  private. Reset deletes all ingested data and clears model
  configuration and keys; it does not auto-backup.

## License

PolyForm Noncommercial License 1.0.0 — see `LICENSE`.
