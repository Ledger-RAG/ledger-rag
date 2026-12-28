# Your documents, your model server

Ledger runs against any OpenAI-compatible LLM server (vLLM, Ollama, llama.cpp,
LM Studio or a hosted API), an OpenAI-compatible embedding server and Qdrant. This is
**single-user mode**: one local access token and no identity provider.

## Single-user mode

`LEDGER_AUTH_MODE=demo` authenticates exactly one user, whoever holds
`LEDGER_DEMO_TOKEN`, in tenant `LEDGER_DEMO_TENANT` (`demo`) with groups
`LEDGER_DEMO_GROUPS` (`["analyst"]`) and the reader, admin and voice roles. Nothing
works without the token, `ledger init` generates a random one, the commands below bind
to loopback only, and `LEDGER_ENVIRONMENT=production` refuses this mode: production
needs OIDC. Do not expose a single-user instance to a network you do not trust.

## With Docker Compose

Engine, web workspace, Qdrant and CPU embeddings, against your LLM:

```bash
cp .env.example .env      # set LEDGER_DEMO_TOKEN and LEDGER_LLM_MODEL (and URL, key)
mkdir -p documents        # put your files here
docker compose up --build -d
docker compose exec engine ledger doctor
docker compose exec engine ledger ingest /documents --published 2025-02-01
docker compose exec engine ledger ask "What was revenue in fiscal 2024?"
```

The workspace is at <http://127.0.0.1:3001>; connect with the token. The first start
downloads the embedding model. The engine reaches a model server on your machine as
`host.docker.internal`, and Qdrant and the embedding server by their service names
(these two replace any `LEDGER_QDRANT_URL` or `LEDGER_EMBEDDING_*` in `.env`).

## Without Docker for the engine

With your own embedding server and Qdrant already running:

```bash
uv sync --frozen
uv run ledger init        # asks for URLs and models, writes .env (mode 600)
uv run ledger doctor
uv run ledger ingest ./documents --company "Northwind Robotics" --published 2025-02-01
uv run ledger ask "What was Northwind Robotics revenue in fiscal 2024?" --as-of 2025-12-31
uv run uvicorn ledger_rag.api.app:app --env-file .env --host 127.0.0.1 --port 8080 --no-access-log
```

`ledger init` takes `--llm-base-url`, `--llm-model`, `--embedding-base-url`,
`--embedding-model` and `--qdrant-url` for unattended use. Keys are taken from
`LEDGER_LLM_API_KEY`, `LEDGER_EMBEDDING_API_KEY` and `LEDGER_QDRANT_API_KEY` or asked
for, never accepted as arguments or printed. The embedding size is detected by one
request (`--embedding-dimensions` skips it, for a server that is not running yet). It
overwrites an existing file only with `--force`. `ledger` reads `.env` in the current
directory (`--env-file` names another); environment variables win over it.

## Ingesting files

`ledger ingest PATH...` takes files and folders. Markdown, HTML, text, CSV and TSV are
read directly; PDF, DOCX, XLSX and PPTX need the `docling` extra, which pulls in PyTorch
and is not in the Docker image:

```bash
uv sync --frozen --package ledger-rag --extra docling
```

- **Document id:** the path relative to the folder you name. Name the same folder again
  to update; naming a file directly gives it just its file name.
- **Re-runs:** unchanged documents are not embedded again. A file you delete stays
  indexed until you delete it (`DELETE /v1/documents/{id}`).
- **Publication date**, which `as_of` filters on, is taken from, in order: the manifest,
  `--published`, the stored date of an unchanged document, and otherwise the file's
  modification time (UTC). The last case is named on each such line of the output. A
  changed document does not keep its old date. Copying files often resets modification
  times, so give real dates.
- **Company** (`--company` or the manifest) is what lets questions that name a company
  prefer its documents. **Groups** (`--group`, repeatable) restrict who can read them.
  A value you do not repeat on a later run stays as stored, so an ACL is never widened
  by leaving out `--group`.
- **Manifest** (`--manifest values.jsonl`), one line per file that needs its own values:

  ```json
  {"file": "2024/annual.md", "published_at": "2025-02-01", "title": "Annual report 2024", "company": "Northwind Robotics", "allowed_groups": ["analyst"]}
  ```

- The PII policy (`LEDGER_PII_MODE`) and audit log apply as they do to the API.
- A failed file is reported and the others continue; the exit code is 1. An unreachable
  embedding server or Qdrant stops the run.

## Company names

Without `LEDGER_PLANNER_GAZETTEER_PATH`, the engine recognizes the company names stored
with the documents (and ticker-style paths such as `ACME/2024/report.md`), separately
for each tenant and set of groups, so no one learns of a company they cannot read. New
names are picked up within a minute, or later on a large index (at most 100 times as long
as reading its document list takes).

## Embedding servers

Ledger sends `dimensions` only when the server's vectors are longer than
`LEDGER_EMBEDDING_DIMENSIONS`. The server must report the model you asked for; if a
gateway reports another name, set `LEDGER_EMBEDDING_SPACE_ID` to a label of your own
for this vector space (for example `vllm:my-embedder`). Model and size are part of the
index identity: changing them needs a new collection.
