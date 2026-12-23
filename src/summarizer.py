import logging
import re
import time
from typing import Any, List, Optional
from google import genai
from google.genai import types
from google.genai.errors import APIError

from src.config import SummaryConfig
from src.diff_parser import split_diff_into_batches
from src.models_resolver import resolve_candidate_models, resolve_model_name
from src.prompt import SUMMARY_SYSTEM_PROMPT, build_user_prompt, build_consolidation_prompt

logger = logging.getLogger("pr_summary.synthesizer")


class QuotaExceededException(RuntimeError):
    """Raised when Google Gemini API quota or rate limits are fully exhausted."""
    def __init__(
        self,
        message: str,
        partial_summary: Optional[str] = None,
        completed_batches: int = 0,
        total_batches: int = 1,
    ):
        super().__init__(message)
        self.partial_summary = partial_summary
        self.completed_batches = completed_batches
        self.total_batches = total_batches


class HighDemandException(RuntimeError):
    """Raised when the Gemini model is experiencing temporary 503/504 high demand, deadline exceeded, or service unavailability."""
    def __init__(
        self,
        message: str,
        partial_summary: Optional[str] = None,
        completed_batches: int = 0,
        total_batches: int = 1,
    ):
        super().__init__(message)
        self.partial_summary = partial_summary
        self.completed_batches = completed_batches
        self.total_batches = total_batches


def extract_retry_delay(error: Exception) -> Optional[float]:
    """
    Extracts recommended retryDelay (in seconds) from a Google GenAI / API error if present.
    Checks structured error details and regex matches in string representation.
    """
    try:
        for attr in ("details", "error", "args"):
            val = getattr(error, attr, None)
            candidates_to_check = [val] if not isinstance(val, (list, tuple)) else list(val)
            for item in candidates_to_check:
                if isinstance(item, dict):
                    details = item.get("details", [])
                    if isinstance(details, list):
                        for d in details:
                            if isinstance(d, dict) and "retryDelay" in d:
                                delay_str = str(d["retryDelay"]).rstrip("s")
                                return float(delay_str)
                    if "retryDelay" in item:
                        delay_str = str(item["retryDelay"]).rstrip("s")
                        return float(delay_str)
    except Exception:
        pass

    err_text = str(error)
    m = re.search(r"['\"]?retryDelay['\"]?\s*:\s*['\"]?([\d\.]+)s?['\"]?", err_text, re.IGNORECASE)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass

    m2 = re.search(r"retry (?:in|after) ([\d\.]+)\s*s", err_text, re.IGNORECASE)
    if m2:
        try:
            return float(m2.group(1))
        except ValueError:
            pass

    return None


class PRSummarizer:
    def __init__(self, config: SummaryConfig):
        self.config = config
        self.client = genai.Client(
            api_key=config.gemini_api_key,
            http_options=types.HttpOptions(timeout=120_000)
        )

    def generate_summary(
        self,
        pr_title: str,
        pr_base: str,
        pr_head: str,
        diff_text: str,
        file_list: List[str],
        existing_summary: Optional[str] = None,
    ) -> str:
        """
        Generates a conceptual summary and domain-grouped changelog for the given PR diff.
        Large diffs exceeding MAX_SUMMARY_DIFF_CHARS are split on file boundaries and merged
        iteratively so trailing files are not dropped.
        If existing_summary is provided, instructs the model to edit and update it rather than rewriting from scratch.
        Tries top candidate models, failing over immediately to alternatives on 429/503/504.
        """
        candidate_models = resolve_candidate_models(self.client, self.config.model_name)
        batches = split_diff_into_batches(diff_text)
        if not batches:
            batches = [(diff_text, file_list)]
        elif len(batches) == 1 and not batches[0][1]:
            batches = [(batches[0][0], file_list)]

        total_batches = len(batches)
        if total_batches > 1:
            logger.info(
                f"Large PR diff ({len(diff_text)} chars, {len(file_list)} files) split into "
                f"{total_batches} batch(es) for iterative synthesis."
            )

        current_summary = existing_summary
        quota_exhausted_models: set[str] = set()
        total_files = len(file_list)

        for batch_idx, (batch_diff, batch_files) in enumerate(batches):
            effective_batch_files = batch_files if batch_files else file_list
            if total_batches > 1:
                logger.info(
                    f"Synthesizing diff batch {batch_idx + 1}/{total_batches} "
                    f"({len(batch_diff)} chars, {len(effective_batch_files)} files)..."
                )
                user_prompt = build_user_prompt(
                    pr_title=pr_title,
                    pr_base=pr_base,
                    pr_head=pr_head,
                    diff_text=batch_diff,
                    file_list=effective_batch_files,
                    existing_summary=current_summary,
                    batch_index=batch_idx + 1,
                    total_batches=total_batches,
                    total_files=total_files,
                )
            else:
                user_prompt = build_user_prompt(
                    pr_title=pr_title,
                    pr_base=pr_base,
                    pr_head=pr_head,
                    diff_text=batch_diff,
                    file_list=effective_batch_files,
                    existing_summary=current_summary,
                )

            models_for_batch = [m for m in candidate_models if m not in quota_exhausted_models]
            last_error: Optional[Exception] = None
            encountered_429 = False
            encountered_503 = False
            batch_result: Optional[str] = None

            for model_name in models_for_batch:
                logger.info(f"Running Gemini summary synthesis with model '{model_name}'...")
                try:
                    summary_text = self._call_model_with_retry(model_name, user_prompt, max_retries=2)
                    if summary_text and summary_text.strip():
                        batch_result = summary_text.strip()
                        break
                except QuotaExceededException as qe:
                    encountered_429 = True
                    quota_exhausted_models.add(model_name)
                    last_error = qe
                    logger.warning(f"Model '{model_name}' quota exhausted. Failing over immediately to next candidate model...")
                except HighDemandException as hde:
                    encountered_503 = True
                    last_error = hde
                    logger.warning(f"Model '{model_name}' experiencing high demand. Failing over immediately to next candidate model...")
                except Exception as e:
                    logger.warning(f"Model '{model_name}' failed to generate summary: {e}")
                    last_error = e

            if batch_result is not None:
                current_summary = batch_result
                continue

            partial_summary = current_summary if batch_idx > 0 else None
            if not models_for_batch or encountered_429:
                raise QuotaExceededException(
                    f"All candidate models exhausted API quota. Last error: {last_error}",
                    partial_summary=partial_summary,
                    completed_batches=batch_idx,
                    total_batches=total_batches,
                )
            if encountered_503:
                raise HighDemandException(
                    f"All candidate models experienced high demand. Last error: {last_error}",
                    partial_summary=partial_summary,
                    completed_batches=batch_idx,
                    total_batches=total_batches,
                )
            raise RuntimeError(f"All candidate models failed to generate summary. Last error: {last_error}")

        if total_batches > 1 and current_summary:
            consolidation_prompt = build_consolidation_prompt(
                pr_title=pr_title,
                pr_base=pr_base,
                pr_head=pr_head,
                draft_summary=current_summary,
                file_list=file_list,
                total_batches=total_batches,
            )
            models_for_polish = [m for m in candidate_models if m not in quota_exhausted_models]
            for model_name in models_for_polish:
                logger.info(
                    f"Running final consolidation pass across {total_batches} batches with model '{model_name}'..."
                )
                try:
                    polished = self._call_model_with_retry(model_name, consolidation_prompt, max_retries=2)
                    if polished and polished.strip():
                        return polished.strip()
                except Exception as e:
                    logger.warning(
                        f"Consolidation pass failed with model '{model_name}': {e}. Trying next candidate or keeping merged draft."
                    )
            logger.warning("Final consolidation pass unavailable; returning merged multi-batch summary draft.")

        return current_summary or ""

    def _call_model_with_retry(self, model_name: str, user_prompt: str, max_retries: int = 2) -> str:
        attempt = 0
        current_thinking_budget = self.config.thinking_budget

        while attempt < max_retries:
            attempt += 1
            try:
                config_kwargs = {
                    "system_instruction": SUMMARY_SYSTEM_PROMPT,
                    "temperature": 0.2,
                    "http_options": types.HttpOptions(timeout=120_000),
                }
                if current_thinking_budget > 0:
                    config_kwargs["thinking_config"] = types.ThinkingConfig(
                        thinking_budget=current_thinking_budget
                    )

                gen_config = types.GenerateContentConfig(**config_kwargs)

                response = self.client.models.generate_content(
                    model=model_name,
                    contents=user_prompt,
                    config=gen_config,
                )

                if response and response.text:
                    return response.text

                raise ValueError("Model returned an empty response.")

            except Exception as e:
                err_str = str(e).lower()

                # Check if thinking_config is unsupported by this model
                if "thinking_config" in err_str or "unsupported field" in err_str:
                    logger.info(f"Model '{model_name}' does not support thinking_config. Retrying without thinking_config...")
                    current_thinking_budget = 0
                    continue

                is_deadline_exceeded = (
                    "504" in err_str
                    or "deadline_exceeded" in err_str
                    or "deadline expired" in err_str
                    or "gateway timeout" in err_str
                )
                is_network_disconnect = any(keyword in err_str for keyword in (
                    "disconnected", "connection reset", "connection refused", "remote protocol error",
                    "timed out", "timeout", "readtimeout", "connecttimeout", "broken pipe", "peer closed"
                ))

                if is_deadline_exceeded:
                    if current_thinking_budget > 0:
                        logger.warning(
                            f"Model '{model_name}' hit deadline exceeded (504): {e}. "
                            f"Disabling thinking budget to reduce generation latency and retrying..."
                        )
                        current_thinking_budget = 0
                        time.sleep(2.0)
                        continue
                    logger.warning(f"Model '{model_name}' hit deadline exceeded (504): {e}")
                    raise HighDemandException(f"Model '{model_name}' hit deadline exceeded (504): {e}") from e

                if is_network_disconnect:
                    if current_thinking_budget > 0:
                        logger.warning(
                            f"Model '{model_name}' encountered network disconnect/timeout: {e}. "
                            f"Disabling thinking budget to reduce generation latency and retrying..."
                        )
                        current_thinking_budget = 0
                        time.sleep(2.0)
                        continue
                    elif attempt < max_retries:
                        backoff_sec = 5.0 * attempt
                        logger.warning(
                            f"Model '{model_name}' encountered network disconnect/timeout: {e}. "
                            f"Backing off for {backoff_sec:.1f}s before retrying (attempt {attempt}/{max_retries})..."
                        )
                        time.sleep(backoff_sec)
                        continue
                    else:
                        logger.warning(f"Model '{model_name}' exhausted retries on network disconnect/timeout: {e}")
                        raise HighDemandException(f"Model '{model_name}' timed out / disconnected: {e}") from e

                is_503 = "503" in err_str or "high demand" in err_str or "unavailable" in err_str or "overloaded" in err_str
                is_429 = "429" in err_str or "quota" in err_str or "exhausted" in err_str or "resourceexhausted" in err_str or "rate limit" in err_str or "too many requests" in err_str

                if is_503 or is_429:
                    reason = "high demand (503)" if is_503 else "rate limit (429)"
                    retry_delay = extract_retry_delay(e)

                    if retry_delay is not None and retry_delay <= 15:
                        backoff_sec = retry_delay + 1
                        if attempt < max_retries:
                            logger.warning(
                                f"Model '{model_name}' encountered {reason}: {e}. "
                                f"Backing off for {backoff_sec:.1f}s before retry..."
                            )
                            time.sleep(backoff_sec)
                            continue
                        else:
                            logger.warning(f"Model '{model_name}' exhausted retries on {reason}: {e}")
                            if is_429:
                                raise QuotaExceededException(f"Model '{model_name}' failed to generate summary (exhausted retries or quota): {e}") from e
                            raise HighDemandException(f"Model '{model_name}' failed to generate summary (high demand / 503): {e}") from e
                    elif retry_delay is not None and retry_delay > 15:
                        logger.warning(
                            f"Model '{model_name}' encountered {reason}: {e}. "
                            f"Recommended retryDelay of {retry_delay:.1f}s exceeds short backoff."
                        )
                        if is_429:
                            raise QuotaExceededException(f"Model '{model_name}' failed to generate summary (exhausted retries or quota): {e}") from e
                        raise HighDemandException(f"Model '{model_name}' failed to generate summary (high demand / 503): {e}") from e
                    else:
                        if attempt < max_retries:
                            backoff_sec = 5.0 * attempt
                            logger.warning(
                                f"Model '{model_name}' encountered {reason}: {e}. "
                                f"Backing off for {backoff_sec:.1f}s before retrying..."
                            )
                            time.sleep(backoff_sec)
                            continue
                        else:
                            logger.warning(f"Model '{model_name}' exhausted retries on {reason}: {e}")
                            if is_429:
                                raise QuotaExceededException(f"Model '{model_name}' failed to generate summary (exhausted retries or quota): {e}") from e
                            raise HighDemandException(f"Model '{model_name}' failed to generate summary (high demand / 503): {e}") from e

                raise

        raise RuntimeError(f"Model '{model_name}' failed to generate summary (exhausted retries or quota).")
