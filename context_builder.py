"""Build a bounded text context from repository files for the LLM."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import PurePosixPath

from github_client import is_probably_binary, safe_decode, should_skip_path


# Total character budget for the prompt payload (leaves room for instructions + response)
MAX_CONTEXT_CHARS = 100_000

# Per-file caps by priority tier
README_MAX = 24_000
CONFIG_MAX = 12_000
SOURCE_MAX = 6_000
TREE_MAX_LINES = 400


@dataclass
class ScoredFile:
    path: str
    score: int
    content: str


@dataclass
class BuildResult:
    context_text: str
    tree_lines: list[str] = field(default_factory=list)


def _score_path(path: str) -> int:
    p = PurePosixPath(path)
    name = p.name.lower()
    parts = [x.lower() for x in p.parts]

    score = 10
    if name == "readme.md" or name.startswith("readme."):
        score += 500
    if name in {
        "pyproject.toml",
        "setup.py",
        "setup.cfg",
        "requirements.txt",
        "requirements-dev.txt",
        "poetry.toml",
        "cargo.toml",
        "go.mod",
        "go.work",
        "package.json",
        "composer.json",
        "gemfile",
        "pom.xml",
        "build.gradle",
        "build.gradle.kts",
        "makefile",
        "dockerfile",
        "docker-compose.yml",
        "docker-compose.yaml",
        "justfile",
        "taskfile.yml",
    }:
        score += 200
    if name.endswith((".toml", ".yaml", ".yml", ".json", ".ini", ".cfg")) and "lock" not in name:
        score += 80
    if name.endswith((".py", ".rs", ".go", ".ts", ".tsx", ".js", ".jsx", ".java", ".kt", ".swift")):
        score += 40
    # Prefer top-level and shallow paths
    depth = len(parts)
    score -= depth * 3
    if any(x in {"src", "lib", "app", "pkg", "cmd", "internal"} for x in parts[:2]):
        score += 25
    return score


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 20] + "\n\n[... truncated ...]\n"


def build_directory_tree(paths: list[str]) -> list[str]:
    """Compact sorted tree (file paths only), limited lines."""
    paths = sorted(set(paths))
    lines: list[str] = []
    for p in paths:
        lines.append(p)
        if len(lines) >= TREE_MAX_LINES:
            lines.append(f"... and {len(paths) - TREE_MAX_LINES} more paths omitted")
            break
    return lines


def collect_repository_context(file_items: list[tuple[str, bytes]]) -> BuildResult:
    """
    file_items: list of (relative_path, raw_bytes) from the zip after filtering size in downloader.
    """
    candidates: list[ScoredFile] = []
    all_paths: list[str] = []

    for rel, data in file_items:
        rel = rel.replace("\\", "/")
        all_paths.append(rel)
        if should_skip_path(rel):
            continue
        if is_probably_binary(data):
            continue
        text = safe_decode(data)
        if text is None:
            continue
        # Skip minified bundles
        if len(text) > 400_000:
            continue
        name = PurePosixPath(rel).name.lower()
        if name.endswith((".min.js", ".min.css", ".map")):
            continue
        score = _score_path(rel)
        candidates.append(ScoredFile(path=rel, score=score, content=text))

    candidates.sort(key=lambda x: (-x.score, x.path))

    tree_lines = build_directory_tree(all_paths)

    chunks: list[str] = []
    header = (
        "Below is information extracted from a public GitHub repository. "
        "Use it to describe what the project does, which technologies it uses, and how it is structured.\n\n"
    )
    chunks.append("## Directory tree (representative)\n")
    chunks.append("\n".join(tree_lines[:TREE_MAX_LINES]))
    chunks.append("\n\n")

    used = len(header) + sum(len(c) for c in chunks)

    def append_section(title: str, path: str, body: str, cap: int) -> bool:
        nonlocal used
        block = f"## {title}: `{path}`\n```\n{_truncate(body, cap)}\n```\n\n"
        if used + len(block) > MAX_CONTEXT_CHARS:
            return False
        chunks.append(block)
        used += len(block)
        return True

    # Pass 1: README and highest-priority configs
    seen: set[str] = set()
    for sf in candidates:
        if sf.path in seen:
            continue
        name = PurePosixPath(sf.path).name.lower()
        if name == "readme.md" or name.startswith("readme."):
            if append_section("README", sf.path, sf.content, README_MAX):
                seen.add(sf.path)

    for sf in candidates:
        if sf.path in seen:
            continue
        name = PurePosixPath(sf.path).name.lower()
        if name in {
            "pyproject.toml",
            "setup.py",
            "setup.cfg",
            "requirements.txt",
            "package.json",
            "cargo.toml",
            "go.mod",
            "dockerfile",
            "makefile",
        }:
            if append_section("Config", sf.path, sf.content, CONFIG_MAX):
                seen.add(sf.path)

    # Pass 2: remaining high-scoring files (mostly source)
    for sf in candidates:
        if sf.path in seen:
            continue
        if sf.score < 50:
            continue
        if append_section("File", sf.path, sf.content, SOURCE_MAX):
            seen.add(sf.path)
        if used >= int(MAX_CONTEXT_CHARS * 0.98):
            break

    # Pass 3: fill remaining budget with any left
    for sf in candidates:
        if sf.path in seen:
            continue
        if append_section("File", sf.path, sf.content, SOURCE_MAX):
            seen.add(sf.path)
        if used >= int(MAX_CONTEXT_CHARS * 0.98):
            break

    body = header + "".join(chunks)
    if len(body) > MAX_CONTEXT_CHARS:
        body = body[: MAX_CONTEXT_CHARS - 30] + "\n\n[... context truncated ...]\n"

    return BuildResult(context_text=body, tree_lines=tree_lines)
