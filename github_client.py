"""Download and unpack public GitHub repositories."""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Iterator
from urllib.parse import urlparse

import httpx

GITHUB_API = "https://api.github.com"


class GitHubClientError(Exception):
    """Base error for GitHub operations."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class RepoMeta:
    owner: str
    name: str
    default_branch: str
    description: str | None
    size: int


def parse_github_url(raw: str) -> tuple[str, str]:
    """
    Extract (owner, repo) from common GitHub URL shapes.
    Accepts https://github.com/org/repo, with or without .git, trailing slashes, fragments.
    """
    raw = raw.strip()
    if not raw:
        raise GitHubClientError("Empty GitHub URL", status_code=400)
    parsed = urlparse(raw)
    host = (parsed.netloc or "").lower()
    if host.startswith("www."):
        host = host[4:]
    if host != "github.com":
        raise GitHubClientError("URL must point to github.com", status_code=400)
    path = parsed.path.strip("/")
    if not path:
        raise GitHubClientError("Invalid GitHub URL: missing owner/repo", status_code=400)
    parts = [p for p in path.split("/") if p]
    if len(parts) < 2:
        raise GitHubClientError("Invalid GitHub URL: need owner and repository name", status_code=400)
    owner, repo = parts[0], parts[1]
    if repo.endswith(".git"):
        repo = repo[:-4]
    if not re.match(r"^[A-Za-z0-9_.-]+$", owner) or not re.match(r"^[A-Za-z0-9_.-]+$", repo):
        raise GitHubClientError("Invalid owner or repository name in URL", status_code=400)
    return owner, repo


def _github_headers(token: str | None) -> dict[str, str]:
    h = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "nebius-academy-summarize/1.0",
    }
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


async def fetch_repo_meta(
    owner: str,
    repo: str,
    *,
    github_token: str | None = None,
    timeout: float = 60.0,
) -> RepoMeta:
    url = f"{GITHUB_API}/repos/{owner}/{repo}"
    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            r = await client.get(url, headers=_github_headers(github_token))
        except httpx.RequestError as e:
            raise GitHubClientError(f"Network error contacting GitHub: {e}", status_code=502) from e
    if r.status_code == 404:
        raise GitHubClientError(
            "Repository not found or not accessible (private repos need a token)",
            status_code=404,
        )
    if r.status_code == 403:
        raise GitHubClientError(
            "GitHub API refused the request (rate limit or forbidden). "
            "Set GITHUB_TOKEN for higher limits.",
            status_code=502,
        )
    if r.status_code != 200:
        raise GitHubClientError(f"GitHub API error: HTTP {r.status_code}", status_code=502)
    data = r.json()
    branch = data.get("default_branch") or "main"
    desc = data.get("description")
    size = int(data.get("size") or 0)
    return RepoMeta(owner=owner, name=repo, default_branch=branch, description=desc, size=size)


async def download_repo_zip(
    owner: str,
    repo: str,
    ref: str,
    *,
    github_token: str | None = None,
    timeout: float = 120.0,
) -> bytes:
    url = f"{GITHUB_API}/repos/{owner}/{repo}/zipball/{ref}"
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
        try:
            r = await client.get(url, headers=_github_headers(github_token))
        except httpx.RequestError as e:
            raise GitHubClientError(f"Failed to download repository archive: {e}", status_code=502) from e
    if r.status_code == 404:
        raise GitHubClientError("Could not download repository archive (not found)", status_code=404)
    if r.status_code != 200:
        raise GitHubClientError(
            f"Could not download repository archive: HTTP {r.status_code}",
            status_code=502,
        )
    return r.content


def iter_zip_text_files(
    zip_bytes: bytes,
    *,
    max_file_bytes: int = 256_000,
) -> Iterator[tuple[str, bytes]]:
    """
    Yield (relative_path, raw_bytes) for non-empty files under the archive root.
    Caller filters by extension and content.
    """
    buf = io.BytesIO(zip_bytes)
    try:
        zf = zipfile.ZipFile(buf)
    except zipfile.BadZipFile as e:
        raise GitHubClientError("Invalid zip archive from GitHub", status_code=502) from e
    with zf:
        names = zf.namelist()
        if not names:
            raise GitHubClientError("Empty repository archive", status_code=422)
        # First entry is the root directory: "owner-repo-sha/"
        root = names[0]
        if not root.endswith("/"):
            # Unusual layout; treat whole archive as flat
            root = ""
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename
            if root and not name.startswith(root):
                rel = name
            elif root:
                rel = name[len(root) :].lstrip("/")
            else:
                rel = name
            rel = rel.replace("\\", "/")
            if not rel or rel.endswith("/"):
                continue
            if info.file_size > max_file_bytes:
                continue
            try:
                data = zf.read(info)
            except zipfile.BadZipFile:
                continue
            if not data:
                continue
            yield rel, data


def is_probably_binary(data: bytes) -> bool:
    if not data:
        return True
    sample = data[: 8192]
    if b"\x00" in sample:
        return True
    text_chars = bytearray(range(32, 127)) + b"\n\r\t\f\v"
    nontext = sum(1 for b in sample if b not in text_chars)
    return nontext / max(len(sample), 1) > 0.30


def should_skip_path(path: str) -> bool:
    p = PurePosixPath(path)
    parts_lower = [x.lower() for x in p.parts]
    skip_dirs = {
        "node_modules",
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "venv",
        ".venv",
        "env",
        ".env",
        "dist",
        "build",
        "target",
        ".next",
        "vendor",
        "pods",
        ".gradle",
        "coverage",
        "htmlcov",
        ".tox",
        "eggs",
        ".eggs",
        "site-packages",
    }
    for part in parts_lower:
        if part in skip_dirs:
            return True
        # Skip hidden path segments except a few that are usually informative
        if part.startswith(".") and part not in {".github", ".env.example"}:
            return True
    suffix = p.suffix.lower()
    skip_suffixes = {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".tgz",
        ".7z",
        ".rar",
        ".exe",
        ".dll",
        ".so",
        ".dylib",
        ".a",
        ".o",
        ".obj",
        ".class",
        ".jar",
        ".woff",
        ".woff2",
        ".ttf",
        ".eot",
        ".mp3",
        ".mp4",
        ".webm",
        ".mov",
        ".pyc",
        ".pyo",
        ".sqlite",
        ".db",
        ".bin",
    }
    if suffix in skip_suffixes:
        return True
    base = p.name.lower()
    lock_names = {
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "poetry.lock",
        "pipfile.lock",
        "gemfile.lock",
        "cargo.lock",
        "composer.lock",
        "go.sum",
    }
    if base in lock_names:
        return True
    return False


def safe_decode(data: bytes) -> str | None:
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return None
