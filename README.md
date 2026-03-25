# GitHub repository summarizer (Nebius Academy assignment)

Small **FastAPI** service with a single endpoint: **`POST /summarize`**. It accepts a public GitHub repository URL, downloads the default branch as a zip from the GitHub API, extracts a bounded text context (tree + prioritized files), and calls **Nebius Token Factory** (OpenAI-compatible) to return `summary`, `technologies`, and `structure`.

## Requirements

- Python **3.10+**
- A **Nebius Token Factory** API key ([Token Factory](https://tokenfactory.nebius.com/)) — set as `NEBIUS_API_KEY` (evaluators will inject their own key).

Optional: `GITHUB_TOKEN` — raises GitHub API rate limits when downloading archives.

## Setup (clean machine)

```bash
cd nebius_academy
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export NEBIUS_API_KEY="your-key-here"
```

Alternatively, copy `.env.example` to `.env` and set variables there — `main.py` loads `.env` automatically via `python-dotenv`.

**Environment variables** (all optional except `NEBIUS_API_KEY` for a working `/summarize`):

| Variable | Required | Description |
|----------|----------|-------------|
| `NEBIUS_API_KEY` | Yes (for LLM) | Nebius Token Factory API key |
| `NEBIUS_BASE_URL` | No | Defaults to `https://api.tokenfactory.nebius.com/v1/` |
| `NEBIUS_MODEL` | No | Defaults to `deepseek-ai/DeepSeek-V3.2` |
| `GITHUB_TOKEN` | No | GitHub token for higher API rate limits |
| `PORT` | No | Only for `python main.py` (default `8000`) |
| `UVICORN_RELOAD` | No | `1`/`true` to enable reload when using `python main.py` |

## Run the server

```bash
source .venv/bin/activate
uvicorn main:app --host 0.0.0.0 --port 8000
```

Or:

```bash
python main.py
```

## Try it

```bash
curl -X POST http://localhost:8000/summarize \
  -H "Content-Type: application/json" \
  -d '{"github_url": "https://github.com/psf/requests"}'
```

`GET /health` returns `{"status":"ok"}`.

## Request / response

**Request body**

```json
{ "github_url": "https://github.com/psf/requests" }
```

**Success (200)**

```json
{
  "summary": "...",
  "technologies": ["Python", "..."],
  "structure": "..."
}
```

**Error**

```json
{ "status": "error", "message": "..." }
```

## Model choice

**`deepseek-ai/DeepSeek-V3.2`** (code default in `llm_client.py`) — strong instruction-following and a large context window; works well with `response_format: json_object` for structured output from long repository excerpts.

Set **`NEBIUS_MODEL`** to another Token Factory model id if you prefer (for example `meta-llama/Meta-Llama-3.1-70B-Instruct`). **`NEBIUS_BASE_URL`** defaults to `https://api.tokenfactory.nebius.com/v1/`.

## How repository contents are handled

1. **Fetch** — GitHub REST API: repo metadata + **zipball** of the default branch (no `git clone`).
2. **Skip** — Dependency dirs (`node_modules`, `vendor`, …), build artifacts, most dot-directories (except `.github`), lockfiles (`package-lock.json`, `poetry.lock`, …), obvious binaries (nul bytes / high non-text ratio), images/fonts/archives, minified assets, and files **larger than 256 KB** at extraction time.
3. **Prioritize** — README variants first, then manifest-style files (`pyproject.toml`, `package.json`, `go.mod`, `Dockerfile`, …), then scored source/config files (language extensions, shallow paths, `src/` / `lib/` / `app/`).
4. **Budget** — Total context for the model is capped at about **100k characters** (tree + file excerpts with per-tier truncation) so large repos do not blow memory or context.

Secrets are never read from the repo beyond what GitHub returns for public archives; **API keys are only taken from the environment**, never from the codebase.

## Files

| File | Role |
|------|------|
| `main.py` | FastAPI app, `/summarize`, error handlers |
| `github_client.py` | URL parsing, GitHub API, zip iteration, path/binary filters |
| `context_builder.py` | Scoring, truncation, assembled prompt context |
| `llm_client.py` | Nebius / OpenAI client, JSON output parsing |
