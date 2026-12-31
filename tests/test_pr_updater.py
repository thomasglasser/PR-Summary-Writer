import unittest
from unittest.mock import MagicMock
from src.pr_updater import (
    update_pr_description_text,
    extract_existing_summary,
    strip_stale_footer,
    build_stale_summary,
    PRUpdater,
    START_TAG,
    END_TAG,
    STALE_FOOTER_TAG,
)


class TestPRUpdater(unittest.TestCase):
    def test_extract_existing_summary_empty(self):
        self.assertIsNone(extract_existing_summary(""))
        self.assertIsNone(extract_existing_summary(None))
        self.assertIsNone(extract_existing_summary("Just some manual notes without markers."))

    def test_extract_existing_summary_valid(self):
        body = (
            f"Some header\n\n{START_TAG}\n## Summary\nExisting summary content.\n{END_TAG}\n\nFooter"
        )
        extracted = extract_existing_summary(body)
        self.assertEqual(extracted, "## Summary\nExisting summary content.")

    def test_extract_existing_summary_legacy_marker(self):
        body = "<!-- PR-SUMMARIZER:START -->\nLegacy summary text\n<!-- PR-SUMMARIZER:END -->"
        extracted = extract_existing_summary(body)
        self.assertEqual(extracted, "Legacy summary text")

    def test_prupdater_get_existing_summary(self):
        mock_pr = MagicMock()
        mock_pr.body = f"{START_TAG}\n## Summary\nPrior content.\n{END_TAG}"
        updater = PRUpdater(mock_pr)
        self.assertEqual(updater.get_existing_summary(), "## Summary\nPrior content.")

    def test_empty_body_starts_directly_with_markers(self):
        summary = "## Summary\nThis is a cool PR."
        res = update_pr_description_text("", summary)
        self.assertNotIn("## Developer Notes & Rationale", res)
        self.assertEqual(res, f"{START_TAG}\n{summary}\n{END_TAG}")

    def test_existing_body_appends_block(self):
        original = "### My Notes\nFixed a critical issue with entity tracking."
        summary = "## Summary\nThis PR fixes tracking."
        res = update_pr_description_text(original, summary)
        self.assertTrue(res.startswith(original))
        self.assertIn(START_TAG, res)
        self.assertIn(summary, res)
        self.assertIn(END_TAG, res)

    def test_existing_markers_replaced_in_place(self):
        developer_intro = "### Architecture Notes\nDecoupled bond storage."
        old_summary = "Old automated text that should disappear."
        developer_outro = "### Testing Checklist\n- [x] Verified in dev environment."

        body_with_markers = (
            f"{developer_intro}\n\n"
            f"{START_TAG}\n{old_summary}\n{END_TAG}\n\n"
            f"{developer_outro}"
        )

        new_summary = "## Summary\nBrand new updated summary."
        updated = update_pr_description_text(body_with_markers, new_summary)

        # Developer notes must remain intact
        self.assertIn(developer_intro, updated)
        self.assertIn(developer_outro, updated)

        # Old summary replaced by new summary
        self.assertNotIn(old_summary, updated)
        self.assertIn(new_summary, updated)

    def test_case_insensitive_legacy_markers_replaced(self):
        body = (
            "Human text\n\n"
            "<!-- PR-SUMMARIZER:START -->\nOld text\n<!-- PR-SUMMARIZER:END -->\n\n"
            "Footer note"
        )
        new_summary = "Fresh summary"
        updated = update_pr_description_text(body, new_summary)
        self.assertIn("Human text", updated)
        self.assertIn("Footer note", updated)
        self.assertNotIn("Old text", updated)
        self.assertIn(new_summary, updated)

    def test_extract_existing_summary_strips_stale_footer(self):
        stale = build_stale_summary("## Summary\nPrior summary.", "temporary AI high demand", "abcdef123456")
        body = f"Human notes\n\n{START_TAG}\n{stale}\n{END_TAG}\n\nOutro"
        self.assertEqual(extract_existing_summary(body), "## Summary\nPrior summary.")

    def test_extract_existing_summary_returns_none_for_footer_only(self):
        footer_only = build_stale_summary(None, "AI API quota/rate limits", "abcdef123456")
        body = f"{START_TAG}\n{footer_only}\n{END_TAG}"
        self.assertIsNone(extract_existing_summary(body))

    def test_build_stale_summary_replaces_existing_footer_without_stacking(self):
        first = build_stale_summary("## Summary\nBase.", "temporary AI high demand", "1111111")
        second = build_stale_summary(first, "AI API quota/rate limits", "2222222")
        self.assertEqual(second.count(STALE_FOOTER_TAG), 1)
        self.assertIn("2222222", second)
        self.assertNotIn("1111111", second)
        self.assertEqual(strip_stale_footer(second), "## Summary\nBase.")

    def test_build_stale_summary_partial_batch_message(self):
        stale = build_stale_summary(
            "## Summary\nPartial.",
            "temporary AI high demand",
            commit_sha="deadbeef99",
            completed_batches=2,
            total_batches=3,
        )
        self.assertIn("processed 2/3 diff batches", stale)
        self.assertIn("deadbee", stale)

    def test_prupdater_mark_stale_and_clear_on_success(self):
        mock_pr = MagicMock()
        mock_pr.number = 42
        mock_pr.body = f"Notes\n\n{START_TAG}\n## Summary\nOld.\n{END_TAG}"
        updater = PRUpdater(mock_pr)
        updater.mark_stale("temporary AI high demand", commit_sha="abc1234567")

        edited_body = mock_pr.edit.call_args.kwargs["body"]
        self.assertIn(STALE_FOOTER_TAG, edited_body)
        self.assertIn("abc1234", edited_body)
        self.assertIn("Notes", edited_body)

        mock_pr.body = edited_body
        updater.update_description("## Summary\nFresh.")
        cleared_body = mock_pr.edit.call_args.kwargs["body"]
        self.assertNotIn(STALE_FOOTER_TAG, cleared_body)
        self.assertIn("## Summary\nFresh.", cleared_body)

    def test_prupdater_mark_stale_comment_mode_reads_sticky_comment(self):
        from src.pr_updater import STICKY_COMMENT_TAG
        existing_comment = MagicMock()
        existing_comment.id = 99
        existing_comment.body = f"{STICKY_COMMENT_TAG}\n## Summary\nSticky prior."
        mock_pr = MagicMock()
        mock_pr.number = 42
        mock_pr.body = "PR body without marker"
        mock_pr.get_issue_comments.return_value = [existing_comment]

        updater = PRUpdater(mock_pr)
        updater.mark_stale("temporary AI high demand", commit_sha="abc1234", target_mode="comment")

        edited_comment = existing_comment.edit.call_args.kwargs["body"]
        self.assertIn("Sticky prior.", edited_comment)
        self.assertIn(STALE_FOOTER_TAG, edited_comment)
        mock_pr.edit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
