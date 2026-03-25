"""GitHub repository summarizer API — Nebius Academy assignment."""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()
from typing import Any

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from context_builder import BuildResult, collect_repository_context
from github_client import (
    GitHubClientError,
    download_repo_zip,
    fetch_repo_meta,
    iter_zip_text_files,
    parse_github_url,
)
from llm_client import LLMError, summarize_repo_with_llm


class APIError(Exception):
    """Application error with HTTP status and a user-facing message."""

    def __init__(self, status_code: int, message: str) -> None:
        self.status_code = status_code
        self.message = message


app = FastAPI(
    title="Repository Summarizer",
    description="POST /summarize — summarize a public GitHub repository using an LLM.",
    version="1.0.0",
)


class SummarizeRequest(BaseModel):
    github_url: str = Field(..., description="HTTPS URL of a public GitHub repository")


class SummarizeResponse(BaseModel):
    summary: str
    technologies: list[str]
    structure: str


class ErrorBody(BaseModel):
    status: str = "error"
    message: str


@app.exception_handler(APIError)
async def api_error_handler(_: Any, exc: APIError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"status": "error", "message": exc.message},
    )


@app.exception_handler(GitHubClientError)
async def github_error_handler(_: Any, exc: GitHubClientError) -> JSONResponse:
    code = exc.status_code or 502
    return JSONResponse(
        status_code=code,
        content={"status": "error", "message": exc.message},
    )


@app.exception_handler(LLMError)
async def llm_error_handler(_: Any, exc: LLMError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"status": "error", "message": exc.message},
    )


@app.exception_handler(RequestValidationError)
async def validation_handler(_: Any, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={
            "status": "error",
            "message": "Invalid request body. Expected JSON with a string field `github_url`.",
        },
    )


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post(
    "/summarize",
    response_model=SummarizeResponse,
    responses={
        400: {"model": ErrorBody},
        404: {"model": ErrorBody},
        413: {"model": ErrorBody},
        422: {"model": ErrorBody},
        429: {"model": ErrorBody},
        500: {"model": ErrorBody},
        502: {"model": ErrorBody},
    },
)
async def summarize(body: SummarizeRequest) -> SummarizeResponse:
    raw_url = body.github_url.strip()
    if not raw_url:
        raise APIError(400, "github_url must be a non-empty string")

    try:
        owner, repo = parse_github_url(raw_url)
    except GitHubClientError:
        raise

    token = os.environ.get("GITHUB_TOKEN")

    meta = await fetch_repo_meta(owner, repo, github_token=token)

    # GitHub `size` is KB (approximate on-disk footprint)
    if meta.size > 500_000:
        raise APIError(
            413,
            "Repository is too large to process in this demo (try a smaller public repo).",
        )

    zbytes = await download_repo_zip(owner, repo, meta.default_branch, github_token=token)

    file_items: list[tuple[str, bytes]] = list(iter_zip_text_files(zbytes))
    if not file_items:
        raise APIError(422, "No readable files found in the repository archive.")

    build: BuildResult = collect_repository_context(file_items)
    if not build.context_text.strip():
        raise APIError(422, "Could not build text context from repository files.")

    result = summarize_repo_with_llm(build.context_text)
    return SummarizeResponse(**result)


# For tests / CLI
def main() -> None:
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "8000")),
        reload=os.environ.get("UVICORN_RELOAD", "").lower() in ("1", "true", "yes"),
    )


if __name__ == "__main__":
    main()
