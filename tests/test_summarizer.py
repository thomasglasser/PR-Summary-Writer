import unittest
from unittest.mock import MagicMock, patch
from src.summarizer import PRSummarizer, extract_retry_delay
from src.config import SummaryConfig


class TestSummarizerDelayAndQuota(unittest.TestCase):
    def setUp(self):
        self.config = SummaryConfig(
            github_token="fake-token",
            gemini_api_key="fake-key",
            github_repository="owner/repo",
            pr_number=1,
            model_name="auto",
            thinking_level="medium",
        )
        with patch("src.summarizer.genai.Client"):
            self.summarizer = PRSummarizer(self.config)

    def test_extract_retry_delay_from_regex(self):
        err_msg = Exception("ResourceExhausted: 429 Resource has been exhausted (e.g. check quota). {'retryDelay': '4.5s'}")
        delay = extract_retry_delay(err_msg)
        self.assertEqual(delay, 4.5)

    def test_extract_retry_delay_from_seconds(self):
        err_msg = Exception("Please retry in 12.0s.")
        delay = extract_retry_delay(err_msg)
        self.assertEqual(delay, 12.0)

    def test_extract_retry_delay_large_daily_quota(self):
        err_msg = Exception("429 Quota exceeded. {'retryDelay': '50908.5s'}")
        delay = extract_retry_delay(err_msg)
        self.assertEqual(delay, 50908.5)
        self.assertTrue(delay > 15.0)

    def test_extract_retry_delay_none_when_absent(self):
        err_msg = Exception("500 Internal Server Error")
        delay = extract_retry_delay(err_msg)
        self.assertIsNone(delay)

    @patch("src.summarizer.time.sleep")
    def test_call_model_with_retry_fails_over_immediately_on_large_retry_delay(self, mock_sleep):
        # Setup generate_content to raise 429 with 50908s retryDelay
        self.summarizer.client.models.generate_content.side_effect = Exception(
            "429 Resource has been exhausted: {'retryDelay': '50908.5s'}"
        )

        with self.assertRaises(RuntimeError) as ctx:
            self.summarizer._call_model_with_retry("gemini-3.8-flash", "test prompt", max_retries=2)

        # Assert time.sleep was NEVER called for the 50908s delay
        mock_sleep.assert_not_called()
        self.assertIn("exhausted retries or quota", str(ctx.exception))

    @patch("src.summarizer.time.sleep")
    def test_call_model_retries_on_network_disconnect(self, mock_sleep):
        mock_response = MagicMock()
        mock_response.text = "Generated summary markdown"

        # First call fails with disconnect, second succeeds
        self.summarizer.client.models.generate_content.side_effect = [
            Exception("Server disconnected without sending a response."),
            mock_response
        ]

        result = self.summarizer._call_model_with_retry("gemini-3.8-flash", "test prompt", max_retries=3)
        self.assertEqual(result, "Generated summary markdown")
        # Assert sleep was called with short 2.0s delay
        mock_sleep.assert_called_with(2.0)

    @patch("src.summarizer.time.sleep")
    def test_call_model_exponential_backoff_on_503(self, mock_sleep):
        mock_response = MagicMock()
        mock_response.text = "Generated summary markdown"

        # First call 503, second call succeeds
        self.summarizer.client.models.generate_content.side_effect = [
            Exception("503 UNAVAILABLE: This model is currently experiencing high demand."),
            mock_response
        ]

        result = self.summarizer._call_model_with_retry("gemini-3.7-flash", "test prompt", max_retries=3)
        self.assertEqual(result, "Generated summary markdown")
        # 5.0 * attempt (attempt=1) -> 5.0
        mock_sleep.assert_called_with(5.0)

    @patch("src.summarizer.resolve_candidate_models", return_value=["gemini-3.8-flash", "gemini-3.7-flash"])
    def test_generate_summary_fails_over_on_quota_exhaustion(self, mock_resolve_models):
        from src.summarizer import QuotaExceededException
        with patch.object(self.summarizer, "_call_model_with_retry") as mock_call:
            mock_call.side_effect = [
                QuotaExceededException("Model quota exceeded"),
                "Summary from 3.7"
            ]
            res = self.summarizer.generate_summary("Title", "main", "feat", "diff", ["file.txt"])
            self.assertEqual(res, "Summary from 3.7")
            self.assertEqual(mock_call.call_count, 2)
            self.assertEqual(mock_call.call_args_list[0][0][0], "gemini-3.8-flash")
            self.assertEqual(mock_call.call_args_list[1][0][0], "gemini-3.7-flash")

    @patch("src.summarizer.resolve_candidate_models", return_value=["gemini-3.8-flash"])
    @patch("src.summarizer.build_user_prompt")
    def test_generate_summary_passes_existing_summary(self, mock_build_prompt, mock_resolve_models):
        mock_build_prompt.return_value = "prompt with existing summary"
        with patch.object(self.summarizer, "_call_model_with_retry", return_value="Updated summary"):
            res = self.summarizer.generate_summary(
                pr_title="PR Title",
                pr_base="main",
                pr_head="feature",
                diff_text="diff content",
                file_list=["test.py"],
                existing_summary="## Summary\nOld summary",
            )
            self.assertEqual(res, "Updated summary")
            mock_build_prompt.assert_called_once_with(
                pr_title="PR Title",
                pr_base="main",
                pr_head="feature",
                diff_text="diff content",
                file_list=["test.py"],
                existing_summary="## Summary\nOld summary",
            )

    @patch("src.summarizer.time.sleep")
    def test_call_model_raises_high_demand_exception_when_exhausted(self, mock_sleep):
        from src.summarizer import HighDemandException
        self.summarizer.client.models.generate_content.side_effect = Exception("503 UNAVAILABLE: high demand")
        with self.assertRaises(HighDemandException):
            self.summarizer._call_model_with_retry("gemini-3.7-flash", "test prompt", max_retries=2)

    @patch("src.summarizer.time.sleep")
    def test_call_model_raises_quota_exceeded_exception_when_exhausted(self, mock_sleep):
        from src.summarizer import QuotaExceededException
        self.summarizer.client.models.generate_content.side_effect = Exception("429 ResourceExhausted: rate limit")
        with self.assertRaises(QuotaExceededException):
            self.summarizer._call_model_with_retry("gemini-3.7-flash", "test prompt", max_retries=2)

    @patch("src.summarizer.time.sleep")
    def test_call_model_raises_high_demand_exception_on_504_when_thinking_disabled(self, mock_sleep):
        from src.summarizer import HighDemandException
        minimal_config = SummaryConfig(
            github_token="fake-token",
            gemini_api_key="fake-key",
            github_repository="owner/repo",
            pr_number=1,
            model_name="auto",
            thinking_level="minimal",
        )
        with patch("src.summarizer.genai.Client") as mock_client_cls:
            summarizer = PRSummarizer(minimal_config)
            # Verify 120s (120_000 ms) timeout is configured on the client
            _, kwargs = mock_client_cls.call_args
            self.assertEqual(kwargs["http_options"].timeout, 120_000)

            summarizer.client.models.generate_content.side_effect = Exception(
                "504 DEADLINE_EXCEEDED. {'error': {'code': 504, 'message': 'Deadline expired before operation could complete.', 'status': 'DEADLINE_EXCEEDED'}}"
            )
            with self.assertRaises(HighDemandException):
                summarizer._call_model_with_retry("gemini-4-hydrogen", "test prompt", max_retries=2)

            # Should fail over immediately without retrying another 120s on the same model
            self.assertEqual(summarizer.client.models.generate_content.call_count, 1)
            mock_sleep.assert_not_called()

    @patch("src.summarizer.resolve_candidate_models", return_value=["gemini-4-hydrogen", "gemini-3.8-flash"])
    def test_generate_summary_raises_high_demand_when_all_models_504(self, mock_resolve_models):
        from src.summarizer import HighDemandException
        minimal_config = SummaryConfig(
            github_token="fake-token",
            gemini_api_key="fake-key",
            github_repository="owner/repo",
            pr_number=1,
            model_name="auto",
            thinking_level="minimal",
        )
        with patch("src.summarizer.genai.Client"):
            summarizer = PRSummarizer(minimal_config)
            summarizer.client.models.generate_content.side_effect = Exception(
                "504 DEADLINE_EXCEEDED. {'error': {'code': 504, 'message': 'Deadline expired before operation could complete.', 'status': 'DEADLINE_EXCEEDED'}}"
            )
            with self.assertRaises(HighDemandException):
                summarizer.generate_summary("Title", "main", "feat", "diff", ["file.txt"])
            self.assertEqual(summarizer.client.models.generate_content.call_count, 2)

    @patch("src.summarizer.time.sleep")
    def test_call_model_downgrades_thinking_level_on_504(self, mock_sleep):
        mock_response = MagicMock()
        mock_response.candidates = []
        mock_response.text = "Recovered summary"
        self.summarizer.client.models.generate_content.side_effect = [
            Exception("504 DEADLINE_EXCEEDED"),
            mock_response,
        ]
        res = self.summarizer._call_model_with_retry(
            "gemini-helium", "test prompt", max_retries=2, thinking_level="medium"
        )
        self.assertEqual(res, "Recovered summary")
        first_cfg = self.summarizer.client.models.generate_content.call_args_list[0].kwargs["config"]
        second_cfg = self.summarizer.client.models.generate_content.call_args_list[1].kwargs["config"]
        self.assertEqual(first_cfg.thinking_config.thinking_level.value, "MEDIUM")
        self.assertEqual(second_cfg.thinking_config.thinking_level.value, "LOW")

    @patch("src.summarizer.resolve_candidate_models", return_value=["gemini-helium", "gemini-4-hydrogen"])
    @patch("src.summarizer.split_diff_into_batches")
    def test_generate_summary_uses_high_thinking_for_consolidation(
        self, mock_split, mock_resolve_models
    ):
        mock_split.return_value = [
            ("diff batch 1", ["src/A.java"]),
            ("diff batch 2", ["src/B.java"]),
        ]
        with patch.object(self.summarizer, "_call_model_with_retry") as mock_call:
            mock_call.side_effect = ["B1", "B2", "Consolidated"]
            res = self.summarizer.generate_summary("T", "main", "feat", "full", ["src/A.java", "src/B.java"])
            self.assertEqual(res, "Consolidated")
            self.assertEqual(mock_call.call_args_list[0].kwargs["thinking_level"], "medium")
            self.assertEqual(mock_call.call_args_list[1].kwargs["thinking_level"], "medium")
            self.assertEqual(mock_call.call_args_list[2].kwargs["thinking_level"], "high")

    @patch("src.summarizer.resolve_candidate_models", return_value=["gemini-helium"])
    @patch("src.summarizer.split_diff_into_batches")
    @patch("src.summarizer.time.monotonic", side_effect=[0.0, 0.0, 0.0, 710.0])
    def test_generate_summary_sets_time_budget_reason(
        self, mock_monotonic, mock_split, mock_resolve_models
    ):
        from src.summarizer import HighDemandException
        mock_split.return_value = [
            ("diff batch 1", ["src/A.java"]),
            ("diff batch 2", ["src/B.java"]),
        ]
        with patch.object(self.summarizer, "_call_model_with_retry", return_value="## Summary\nB1"):
            with self.assertRaises(HighDemandException) as ctx:
                self.summarizer.generate_summary("T", "main", "feat", "full", ["src/A.java", "src/B.java"])
            self.assertEqual(ctx.exception.reason, "the summary time budget")
            self.assertEqual(ctx.exception.partial_summary, "## Summary\nB1")
            self.assertEqual(ctx.exception.completed_batches, 1)
            self.assertEqual(ctx.exception.total_batches, 2)

    @patch("src.summarizer.resolve_candidate_models", return_value=["gemini-helium", "gemini-4-hydrogen"])
    @patch("src.summarizer.split_diff_into_batches")
    def test_generate_summary_merges_multiple_batches_and_skips_quota_exhausted_model(
        self, mock_split, mock_resolve_models
    ):
        from src.summarizer import QuotaExceededException
        mock_split.return_value = [
            ("diff batch 1", ["src/A.java"]),
            ("diff batch 2", ["src/B.java"]),
        ]
        with patch.object(self.summarizer, "_call_model_with_retry") as mock_call:
            mock_call.side_effect = [
                QuotaExceededException("Daily quota hit"),
                "## Summary\nBatch 1",
                "## Summary\nBatch 1 + 2 draft",
                "## Summary\nConsolidated Batch 1 + 2",
            ]
            res = self.summarizer.generate_summary("Title", "main", "feat", "full diff", ["src/A.java", "src/B.java"])
            self.assertEqual(res, "## Summary\nConsolidated Batch 1 + 2")
            # Batch 2 and consolidation must skip quota-exhausted gemini-helium and go straight to gemini-4-hydrogen
            called_models = [c.args[0] for c in mock_call.call_args_list]
            self.assertEqual(
                called_models,
                ["gemini-helium", "gemini-4-hydrogen", "gemini-4-hydrogen", "gemini-4-hydrogen"],
            )
            # Final call should be the consolidation prompt containing the merged draft
            self.assertIn("Consolidation & Deduplication Instructions", mock_call.call_args_list[3].args[1])
            self.assertIn("Batch 1 + 2 draft", mock_call.call_args_list[3].args[1])

    @patch("src.summarizer.resolve_candidate_models", return_value=["gemini-helium"])
    @patch("src.summarizer.split_diff_into_batches")
    def test_generate_summary_keeps_merged_draft_when_consolidation_fails(
        self, mock_split, mock_resolve_models
    ):
        from src.summarizer import HighDemandException
        mock_split.return_value = [
            ("diff batch 1", ["src/A.java"]),
            ("diff batch 2", ["src/B.java"]),
        ]
        with patch.object(self.summarizer, "_call_model_with_retry") as mock_call:
            mock_call.side_effect = [
                "## Summary\nBatch 1",
                "## Summary\nMerged Draft",
                HighDemandException("503 on polish"),
            ]
            res = self.summarizer.generate_summary("Title", "main", "feat", "full diff", ["src/A.java", "src/B.java"])
            self.assertEqual(res, "## Summary\nMerged Draft")

    @patch("src.summarizer.resolve_candidate_models", return_value=["gemini-helium"])
    @patch("src.summarizer.split_diff_into_batches")
    def test_generate_summary_exposes_partial_summary_when_later_batch_fails(
        self, mock_split, mock_resolve_models
    ):
        from src.summarizer import HighDemandException
        mock_split.return_value = [
            ("diff batch 1", ["src/A.java"]),
            ("diff batch 2", ["src/B.java"]),
            ("diff batch 3", ["src/C.java"]),
        ]
        with patch.object(self.summarizer, "_call_model_with_retry") as mock_call:
            mock_call.side_effect = [
                "## Summary\nAfter batch 1",
                HighDemandException("503 high demand"),
            ]
            with self.assertRaises(HighDemandException) as ctx:
                self.summarizer.generate_summary(
                    "Title", "main", "feat", "full diff", ["src/A.java", "src/B.java", "src/C.java"]
                )
            self.assertEqual(ctx.exception.partial_summary, "## Summary\nAfter batch 1")
            self.assertEqual(ctx.exception.completed_batches, 1)
            self.assertEqual(ctx.exception.total_batches, 3)

    def test_build_user_prompt_lists_up_to_300_files_and_batch_header(self):
        from src.prompt import build_user_prompt
        files = [f"src/File{i}.java" for i in range(300)]
        prompt = build_user_prompt(
            pr_title="Massive Refactor",
            pr_base="main",
            pr_head="refactor",
            diff_text="diff",
            file_list=files,
            existing_summary="## Summary\nBatch 1 done.",
            batch_index=2,
            total_batches=3,
            total_files=300,
        )
        self.assertIn("src/File299.java", prompt)
        self.assertNotIn("more files", prompt)
        self.assertIn("Diff Batch 2/3", prompt)
        self.assertIn("This is batch 2 of 3 for a large Pull Request", prompt)


if __name__ == "__main__":
    unittest.main()
