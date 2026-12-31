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


MAX_SUMMARY_DIFF_CHARS = 120_000
MAX_FILE_DIFF_CHARS = 15_000
SUMMARY_CONTEXT_LINES = 1


def compact_diff_for_summary(
    diff_text: str,
    context_lines: int = SUMMARY_CONTEXT_LINES,
    max_file_chars: int = MAX_FILE_DIFF_CHARS,
) -> str:
    """
    Compacts a unified diff for conceptual PR summarization by:
    - Stripping noisy metadata (`index`, `similarity index`, duplicate `---`/`+++` headers)
      while keeping `diff --git`, mode changes, and rename headers.
    - Trimming unchanged context lines inside each hunk to `context_lines` lines around changes.
    - Capping oversized individual file diffs with an added/removed line count summary.
    """
    if not diff_text or not diff_text.strip():
        return ""

    file_chunks = [c for c in re.split(r"(?=^diff --git )", diff_text, flags=re.MULTILINE) if c.strip()]
    compacted_chunks: List[str] = []

    for chunk in file_chunks:
        lines = chunk.splitlines()
        out_lines: List[str] = []
        hunk_lines: List[str] = []
        in_hunk = False

        def _flush_hunk() -> None:
            if not hunk_lines:
                return
            changed_indices = [
                i for i, l in enumerate(hunk_lines)
                if l.startswith("+") or l.startswith("-")
            ]
            if not changed_indices:
                return
            keep = [False] * len(hunk_lines)
            for idx in changed_indices:
                start = max(0, idx - context_lines)
                end = min(len(hunk_lines), idx + context_lines + 1)
                for k in range(start, end):
                    keep[k] = True
            for i, l in enumerate(hunk_lines):
                if keep[i]:
                    out_lines.append(l)

        for line in lines:
            if line.startswith("diff --git "):
                in_hunk = False
                out_lines.append(line)
            elif line.startswith("@@ "):
                _flush_hunk()
                hunk_lines = []
                in_hunk = True
                out_lines.append(line)
            elif not in_hunk:
                if line.startswith(("new file mode", "deleted file mode", "rename from", "rename to", "Binary files")):
                    out_lines.append(line)
                # Skip noisy `index ...`, `similarity index`, `---`, `+++`, etc.
            else:
                hunk_lines.append(line)

        _flush_hunk()
        compacted = "\n".join(out_lines) + "\n"

        if len(compacted) > max_file_chars:
            kept_prefix = compacted[:max_file_chars]
            omitted = compacted[max_file_chars:]
            omitted_added = sum(1 for l in omitted.splitlines() if l.startswith("+"))
            omitted_removed = sum(1 for l in omitted.splitlines() if l.startswith("-"))
            compacted = (
                f"{kept_prefix}\n"
                f"... [+{omitted_added} / -{omitted_removed} lines omitted for summary compaction] ...\n"
            )

        compacted_chunks.append(compacted)

    return "".join(compacted_chunks)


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
