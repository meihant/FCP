import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest

from kllm_anonymization import EntitySpan, KLLM_SPECIAL_TOKENS, anonymize_text


class AnonymizationTests(unittest.TestCase):
    def test_repeated_exact_surface_reuses_document_local_identifier(self):
        """Verify repeated exact surface reuses document local identifier."""
        text = "Paris borders nothing here. Paris is old."
        result, audit = anonymize_text(
            text,
            [EntitySpan(0, 5, "GPE", "Paris"), EntitySpan(text.rindex("Paris"), text.rindex("Paris") + 5, "GPE", "Paris")],
        )
        self.assertEqual(audit[0]["placeholder"], audit[1]["placeholder"])
        self.assertEqual(result.count(audit[0]["placeholder"]), 2)

    def test_numbers_are_retained(self):
        """Verify numbers are retained."""
        text = "Ada arrived in 1840."
        result, audit = anonymize_text(
            text,
            [EntitySpan(0, 3, "PERSON", "Ada"), EntitySpan(15, 19, "DATE", "1840")],
        )
        self.assertIn("1840", result)
        self.assertEqual(len(audit), 1)

    def test_overlap_prefers_longest_span(self):
        """Verify overlap prefers longest span."""
        text = "New York City"
        result, audit = anonymize_text(
            text,
            [EntitySpan(0, 8, "GPE", "New York"), EntitySpan(0, 13, "GPE", "New York City")],
        )
        self.assertEqual(len(audit), 1)
        self.assertEqual(audit[0]["surface"], "New York City")
        self.assertNotIn("City", result)

    def test_expected_reserved_token_count(self):
        """Verify expected reserved token count."""
        self.assertEqual(len(KLLM_SPECIAL_TOKENS), 111)


if __name__ == "__main__":
    unittest.main()
