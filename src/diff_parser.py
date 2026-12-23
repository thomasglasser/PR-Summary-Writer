import os
import re
from typing import List, Dict, Tuple

IGNORED_SUFFIXES = (
    # Binaries and media
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico",
    ".ogg", ".mp3", ".wav",
    ".jar", ".zip", ".tar", ".gz", ".7z",
    ".class", ".pyc", ".exe", ".dll", ".so", ".dylib",
    # 3D models and raw assets
    ".geo.json", ".obj", ".blend", ".fbx",
    # Lockfiles
    ".lock",
)

IGNORED_PATH_PATTERNS = [
    r"gradle\.lockfile$",
    r"package-lock\.json$",
    r"yarn\.lock$",
    r"pnpm-lock\.yaml$",
    r"(?:^|/)\.gradle/",
    r"(?:^|/)assets/",
    r"(?:^|/)build/",
    r"(?:^|/)dist/",
    r"(?:^|/)out/",
    r"(?:^|/)bin/",
    r"(?:^|/)\.idea/",
    r"(?:^|/)\.vscode/",
    r"(?:^|/)src/generated/",
]


MAX_SUMMARY_DIFF_CHARS = 250_000


def is_summarizable_file(file_path: str) -> bool:
    """
    Returns True if the file should be included in the PR diff analysis.
    Filters out binaries, lockfiles, heavy assets, and generated build folders.
    """
    clean_path = file_path.replace("\\", "/").strip().lower()
    if clean_path.endswith(IGNORED_SUFFIXES):
        return False
    for pat in IGNORED_PATH_PATTERNS:
        if re.search(pat, clean_path, re.IGNORECASE):
            return False
    return True


def filter_diff_for_summary(raw_diff: str, truncate: bool = True) -> Tuple[str, List[str], List[str]]:
    """
    Parses a unified diff, keeping only summarizable files.
    Returns:
      (filtered_diff_text, list_of_included_files, list_of_ignored_files)
    """
    if not raw_diff:
        return "", [], []

    # Split unified diff into per-file chunks
    file_chunks = re.split(r"(?=^diff --git )", raw_diff, flags=re.MULTILINE)
    included_chunks: List[str] = []
    included_files: List[str] = []
    ignored_files: List[str] = []

    for chunk in file_chunks:
        if not chunk.strip():
            continue

        match = re.search(r"^diff --git a/(.*?) b/(.*?)$", chunk, re.MULTILINE)
        if not match:
            # If header missing, include chunk defensively
            included_chunks.append(chunk)
            continue

        file_path = match.group(2)
        if is_summarizable_file(file_path):
            included_files.append(file_path)
            included_chunks.append(chunk)
        else:
            ignored_files.append(file_path)

    combined_diff = "".join(included_chunks)

    # Optionally truncate combined diff for callers expecting a single bounded string
    if truncate and len(combined_diff) > MAX_SUMMARY_DIFF_CHARS:
        combined_diff = combined_diff[:MAX_SUMMARY_DIFF_CHARS] + "\n\n... [Diff truncated for context length] ...\n"

    return combined_diff, included_files, ignored_files


def split_diff_into_batches(
    diff_text: str,
    max_chars_per_batch: int = MAX_SUMMARY_DIFF_CHARS,
) -> List[Tuple[str, List[str]]]:
    """
    Splits a unified diff into ordered (batch_diff_text, batch_file_list) batches
    respecting `diff --git ` file boundaries so large PRs can be summarized iteratively
    without silently dropping trailing files.

    If an individual file chunk exceeds `max_chars_per_batch`, only that file chunk is
    truncated so other files in the PR remain intact.
    """
    if not diff_text or not diff_text.strip():
        return []

    file_chunks = [c for c in re.split(r"(?=^diff --git )", diff_text, flags=re.MULTILINE) if c.strip()]
    if not file_chunks:
        return []

    batches: List[Tuple[str, List[str]]] = []
    current_chunks: List[str] = []
    current_files: List[str] = []
    current_len = 0

    for chunk in file_chunks:
        match = re.search(r"^diff --git a/(.*?) b/(.*?)$", chunk, re.MULTILINE)
        file_path = match.group(2) if match else None

        if len(chunk) > max_chars_per_batch:
            chunk = chunk[:max_chars_per_batch] + "\n\n... [File diff truncated for context length] ...\n"

        chunk_len = len(chunk)
        if current_chunks and current_len + chunk_len > max_chars_per_batch:
            batches.append(("".join(current_chunks), current_files))
            current_chunks = []
            current_files = []
            current_len = 0

        current_chunks.append(chunk)
        if file_path:
            current_files.append(file_path)
        current_len += chunk_len

    if current_chunks:
        batches.append(("".join(current_chunks), current_files))

    return batches
