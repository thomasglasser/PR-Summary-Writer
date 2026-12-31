import unittest
from src.diff_parser import (
    MAX_SUMMARY_DIFF_CHARS,
    is_summarizable_file,
    filter_diff_for_summary,
    compact_diff_for_summary,
    split_diff_into_batches,
)


class TestDiffParser(unittest.TestCase):
    def test_is_summarizable_file(self):
        # Code and configs should be included
        self.assertTrue(is_summarizable_file("src/main/java/com/example/MyClass.java"))
        self.assertTrue(is_summarizable_file("src/main/resources/data/mod/recipe.json"))
        self.assertTrue(is_summarizable_file("build.gradle"))
        self.assertTrue(is_summarizable_file("src/script.py"))

        # Assets, models, locks, and binaries should be excluded
        self.assertFalse(is_summarizable_file("assets/mod/textures/item.png"))
        self.assertFalse(is_summarizable_file("assets/mod/geo/item.geo.json"))
        self.assertFalse(is_summarizable_file("gradle.lockfile"))
        self.assertFalse(is_summarizable_file("package-lock.json"))
        self.assertFalse(is_summarizable_file("build/classes/MyClass.class"))
        self.assertFalse(is_summarizable_file(".gradle/cache.bin"))

    def test_filter_diff_for_summary(self):
        sample_diff = (
            "diff --git a/src/MyClass.java b/src/MyClass.java\n"
            "index 123..456 100644\n"
            "--- a/src/MyClass.java\n"
            "+++ b/src/MyClass.java\n"
            "@@ -1,3 +1,4 @@\n"
            "+// new code\n"
            "diff --git a/assets/texture.png b/assets/texture.png\n"
            "index 000..111 100644\n"
            "Binary files differ\n"
            "diff --git a/gradle.lockfile b/gradle.lockfile\n"
            "index 222..333 100644\n"
            "--- a/gradle.lockfile\n"
            "+++ b/gradle.lockfile\n"
            "+locked\n"
        )
        filtered_diff, included, ignored = filter_diff_for_summary(sample_diff)
        self.assertIn("src/MyClass.java", included)
        self.assertIn("assets/texture.png", ignored)
        self.assertIn("gradle.lockfile", ignored)
        self.assertIn("+// new code", filtered_diff)
        self.assertNotIn("Binary files differ", filtered_diff)

    def test_max_summary_diff_chars_tuned(self):
        self.assertEqual(MAX_SUMMARY_DIFF_CHARS, 180_000)

    def test_compact_diff_for_summary_strips_noise_and_trims_context(self):
        noisy_diff = (
            "diff --git a/src/MyClass.java b/src/MyClass.java\n"
            "index 1111111..2222222 100644\n"
            "new file mode 100644\n"
            "--- a/src/MyClass.java\n"
            "+++ b/src/MyClass.java\n"
            "@@ -1,9 +1,10 @@\n"
            " ctx1\n"
            " ctx2\n"
            " ctx3\n"
            "+newLine();\n"
            " ctx4\n"
            " ctx5\n"
            " ctx6\n"
        )
        compacted = compact_diff_for_summary(noisy_diff, context_lines=1)
        self.assertIn("diff --git a/src/MyClass.java b/src/MyClass.java", compacted)
        self.assertIn("new file mode 100644", compacted)
        self.assertNotIn("index 1111111..2222222", compacted)
        self.assertNotIn("--- a/src/MyClass.java", compacted)
        self.assertNotIn("+++ b/src/MyClass.java", compacted)
        self.assertIn(" ctx3", compacted)
        self.assertIn("+newLine();", compacted)
        self.assertIn(" ctx4", compacted)
        self.assertNotIn(" ctx1", compacted)
        self.assertNotIn(" ctx6", compacted)

    def test_compact_diff_for_summary_caps_oversized_file(self):
        huge = (
            "diff --git a/src/Huge.json b/src/Huge.json\n"
            "--- a/src/Huge.json\n"
            "+++ b/src/Huge.json\n"
            "@@ -1 +1,500 @@\n"
            + "".join(f"+  \"k{i}\": \"value_{i}\",\n" for i in range(400))
        )
        compacted = compact_diff_for_summary(huge, max_file_chars=500)
        self.assertIn("lines omitted for summary compaction", compacted)
        self.assertIn("+379 / -0", compacted)
        self.assertLess(len(compacted), 800)

    def test_filter_diff_truncate_false_preserves_full_diff(self):
        big_chunk = (
            "diff --git a/src/Big.java b/src/Big.java\n"
            "--- a/src/Big.java\n"
            "+++ b/src/Big.java\n"
            "@@ -1 +1 @@\n+" + ("a" * (MAX_SUMMARY_DIFF_CHARS + 500)) + "\n"
        )
        filtered_full, included, _ = filter_diff_for_summary(big_chunk, truncate=False)
        self.assertEqual(included, ["src/Big.java"])
        self.assertEqual(len(filtered_full), len(big_chunk))

        filtered_truncated, _, _ = filter_diff_for_summary(big_chunk, truncate=True)
        self.assertIn("Diff truncated for context length", filtered_truncated)

    def test_split_diff_into_batches_multiple_files(self):
        chunks = [
            f"diff --git a/src/File{i}.java b/src/File{i}.java\n"
            f"--- a/src/File{i}.java\n"
            f"+++ b/src/File{i}.java\n"
            f"@@ -1 +1 @@\n+" + ("x" * 100) + "\n"
            for i in range(5)
        ]
        diff_text = "".join(chunks)
        batches = split_diff_into_batches(diff_text, max_chars_per_batch=400)
        self.assertGreater(len(batches), 1)
        all_batched_files = [f for _, files in batches for f in files]
        self.assertEqual(all_batched_files, [f"src/File{i}.java" for i in range(5)])

    def test_split_diff_into_batches_truncates_oversized_single_file(self):
        huge = (
            "diff --git a/src/Huge.java b/src/Huge.java\n"
            "--- a/src/Huge.java\n"
            "+++ b/src/Huge.java\n"
            "@@ -1 +1 @@\n+" + ("y" * 500) + "\n"
        )
        normal = (
            "diff --git a/src/Small.java b/src/Small.java\n"
            "--- a/src/Small.java\n"
            "+++ b/src/Small.java\n"
            "@@ -1 +1 @@\n+int x = 1;\n"
        )
        batches = split_diff_into_batches(huge + normal, max_chars_per_batch=200)
        self.assertEqual(len(batches), 2)
        self.assertEqual(batches[0][1], ["src/Huge.java"])
        self.assertIn("File diff truncated for context length", batches[0][0])
        self.assertEqual(batches[1][1], ["src/Small.java"])
        self.assertIn("int x = 1;", batches[1][0])

    def test_split_diff_handles_300_changed_files(self):
        diff_text = "".join(
            f"diff --git a/src/File{i:03d}.java b/src/File{i:03d}.java\n"
            f"--- a/src/File{i:03d}.java\n"
            f"+++ b/src/File{i:03d}.java\n"
            f"@@ -1 +1 @@\n+" + ("z" * 1500) + "\n"
            for i in range(300)
        )
        batches = split_diff_into_batches(diff_text)
        self.assertGreaterEqual(len(batches), 2)
        all_files = [f for _, files in batches for f in files]
        self.assertEqual(len(all_files), 300)
        self.assertEqual(all_files[0], "src/File000.java")
        self.assertEqual(all_files[-1], "src/File299.java")


if __name__ == "__main__":
    unittest.main()
