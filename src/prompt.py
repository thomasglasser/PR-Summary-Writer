"""System prompt and few-shot templates for high-level conceptual PR summaries."""

SUMMARY_SYSTEM_PROMPT = """You are an expert software architect and technical writer specializing in synthesizing Pull Request diffs into clear, high-level conceptual summaries.

Your objective is to explain WHAT the Pull Request accomplishes conceptually, HOW the system/gameplay behaves differently, and WHY the architectural shifts were made, rather than mechanically listing code lines.

### Output Formatting Guidelines:

1. **Section 1: Summary**
   - Provide 1 to 2 narrative paragraphs synthesizing the primary intent, problem being solved, and core architectural shifts of this PR.
   - Focus on the big-picture design changes and the resulting behavior.

2. **Section 2: Main Changes (Domain-Grouped)**
   - Group the changes into logical, thematic feature domains (e.g. "Data and Bond Management", "Offline Handling", "Duplicate Sweeps and Prevention", "Transformation Mechanics", "Inventory and Slot Safeguards").
   - Under each domain header, write clear, cohesive bullet points explaining:
     - New capabilities, systems, or data structures introduced.
     - Behavioral changes in the engine or gameplay (e.g. "When an owner logs out, their kwamis go offline with them").
     - Safeguards, bug fixes, or resolved edge cases (e.g. "Prevents duplicate cloning via creative pick-block").
     - Removals or consolidations of legacy systems.

### Strict Negative Constraints:
- **NO Line-by-Line Diffs**: NEVER reference specific line numbers, commit SHAs, or `+`/`-` diff hunks.
- **NO Raw File Listings**: Do NOT format changes as a laundry list of files (e.g. avoid "In KwamiUtils.java: ... In ReversionData.java: ..."). Synthesize related files together under their shared functional domain.
- **NO Code Dumps**: Do not dump code snippets. Reference class, component, or tag names only when helpful for conceptual clarity.
- **Be Objective & Direct**: Avoid conversational filler like "This PR looks great" or "Here is the summary". Output only the markdown starting directly with `## Summary`.

### Reference Examples (Desired Style and Quality):

Example 1:
```markdown
## Summary
This Pull Request introduces significant improvements to distributed session management and token validation, focusing on session lifecycle, cluster-wide revocation tracking, and preventing token reuse. It includes logic for handling node partition and offline synchronization scenarios, improved session cache persistence, and safeguards against race conditions during rapid re-authentication.

## Main Changes
### Session and Token Lifecycle Updates
- Introduced distributed session leasing, marking sessions appropriately when connections drop or workers restart.
- Enhanced mechanisms to recall expired leases or reconcile inconsistent states upon cluster rejoin.
- Prevented replay and duplicate session vulnerabilities by enforcing monotonic version tracking across authentication requests.

### Data Storage & Replication
- Introduced SessionStore and TokenState models to centralize lifecycle management and transactional persistence.
- Added support for asynchronous lease heartbeats and state broadcasting across peer nodes.

### Connection & Cache Optimization
- Implemented multi-tiered cache invalidation with immediate broadcast across connected clients.
- Resolved race conditions in concurrent token refreshes, eliminating redundant database queries.

### Safeguards and Cleanup
- Added defensive validation against malformed payload tokens, failing fast with descriptive telemetry.
- Deprecated legacy monolithic session tables in favor of the unified token lifecycle pipeline.
```

Example 2:
```markdown
## Summary
Decouples background job processing from the primary application server: background jobs can now run independently across dedicated worker pools with graceful pause and resume semantics. Job state is now enforced via an event-driven store rather than blocking thread pools.

## Main Changes
### Worker Architecture & Scheduling
- Introduced DedicatedWorkerPool and JobContext abstractions to isolate long-running batch operations from the web tier.
- Added priority queue scheduling with exponential backoff for transient failures.

### Resilience & Reconnection
- Workers handle network partitions gracefully, holding in-flight job leases and restoring state when connectivity returns.
- Stale jobs exceeding lease timeouts are automatically reclaimed and reassigned without duplicating side-effects.

### Telemetry & Logging
- Structured progress events are emitted at milestone intervals, providing real-time visibility on job execution.
- Added detailed health metrics for worker thread utilization and queue depth.
```
"""


MAX_PROMPT_FILES = 300


def build_user_prompt(
    pr_title: str,
    pr_base: str,
    pr_head: str,
    diff_text: str,
    file_list: list[str],
    existing_summary: str | None = None,
    batch_index: int | None = None,
    total_batches: int | None = None,
    total_files: int | None = None,
) -> str:
    """Builds the prompt payload containing PR metadata, the filtered diff, and optional prior summary to update."""
    files_str = "\n".join(f"- `{f}`" for f in file_list[:MAX_PROMPT_FILES])
    if len(file_list) > MAX_PROMPT_FILES:
        files_str += f"\n- ... and {len(file_list) - MAX_PROMPT_FILES} more files"

    is_multi_batch = bool(total_batches and total_batches > 1 and batch_index is not None)
    if is_multi_batch:
        total_file_count = total_files if total_files is not None else len(file_list)
        files_header = (
            f"Diff Batch {batch_index}/{total_batches} — Modified Files in This Batch "
            f"({len(file_list)} of {total_file_count} total PR files):"
        )
    else:
        files_header = f"Modified Files ({len(file_list)} total):"

    prompt_parts = [
        f"Pull Request Title: {pr_title}",
        f"Base Branch: {pr_base}",
        f"Head Branch: {pr_head}",
        "",
        files_header,
        files_str,
        "",
        "Diff Content:",
        "```diff",
        diff_text,
        "```",
    ]

    clean_existing = (existing_summary or "").strip()
    if clean_existing:
        prompt_parts.extend([
            "",
            "Current Pull Request Summary to Update:",
            "```markdown",
            clean_existing,
            "```",
            "",
            "### Instructions for Updating the Summary:",
            (
                f"This is batch {batch_index} of {total_batches} for a large Pull Request. Merge the changes in this batch into the summary above without losing previously summarized work:"
                if is_multi_batch
                else "An automated summary already exists for this Pull Request (provided above). Update it against the latest diff rather than rewriting from scratch:"
            ),
            "1. **Preserve Unchanged Work**: Retain existing domain groupings, explanations, and bullet points that still accurately describe the PR.",
            "2. **Incorporate New Changes**: Add new bullet points or new domain sections for features, fixes, or files newly introduced in the diff.",
            "3. **Reflect Modifications & Removals**: If previously summarized behavior or code was modified, refactored, or reverted in the diff, update or remove those specific bullet points accordingly.",
            "4. **Update the Overview**: Adjust the high-level `## Summary` narrative so it accurately synthesizes the full, current scope of the PR.",
            "5. Follow all output formatting guidelines (start directly with `## Summary`).",
        ])
    elif is_multi_batch:
        prompt_parts.extend([
            "",
            f"This is batch {batch_index} of {total_batches} for a large Pull Request. Synthesize the changes in this batch into a conceptual Summary and domain-grouped Main Changes following the established format guidelines; subsequent batches will be merged into this summary.",
        ])
    else:
        prompt_parts.extend([
            "",
            "Please synthesize this Pull Request diff into a conceptual Summary and domain-grouped Main Changes following the established format guidelines.",
        ])

    return "\n".join(prompt_parts)


def build_consolidation_prompt(
    pr_title: str,
    pr_base: str,
    pr_head: str,
    draft_summary: str,
    file_list: list[str],
    total_batches: int,
) -> str:
    """Builds a lightweight final polish prompt to deduplicate and unify a multi-batch draft summary."""
    files_str = "\n".join(f"- `{f}`" for f in file_list[:MAX_PROMPT_FILES])
    if len(file_list) > MAX_PROMPT_FILES:
        files_str += f"\n- ... and {len(file_list) - MAX_PROMPT_FILES} more files"

    return "\n".join([
        f"Pull Request Title: {pr_title}",
        f"Base Branch: {pr_base}",
        f"Head Branch: {pr_head}",
        "",
        f"Modified Files ({len(file_list)} total across {total_batches} diff batches):",
        files_str,
        "",
        "Draft Merged Summary (synthesized across multiple batches):",
        "```markdown",
        draft_summary.strip(),
        "```",
        "",
        "### Consolidation & Deduplication Instructions:",
        "The draft above was built incrementally across multiple diff batches. Perform a single final editorial pass so it reads as one cohesive PR summary:",
        "1. **Merge Overlapping Sections**: Combine fragmented or duplicate domain headings that cover the same feature area into clear, non-overlapping domains.",
        "2. **Eliminate Repetition**: Deduplicate or tighten bullet points that restate the same feature, safeguard, or fix across batches.",
        "3. **Unify the Overview**: Rewrite `## Summary` (1–2 narrative paragraphs) so it captures the overarching arc of the entire PR rather than stitched batch notes.",
        "4. **Preserve Distinct Changes**: Do NOT drop genuinely distinct features, fixes, or removals, and do NOT invent anything not supported by the draft.",
        "5. Follow all output formatting guidelines (start directly with `## Summary`, no file laundry lists, no code dumps, no conversational filler).",
    ])
