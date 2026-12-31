import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agent_team_cleaning import (CleaningTeam, CleanerAgent, ProfilerAgent,
                                 ValidatorAgent, is_missing, messy_sample,
                                 quality_score, to_number)


class TestHelpers(unittest.TestCase):
    def test_missing_markers(self):
        for value in ("", " NA ", "null", None, "?"):
            self.assertTrue(is_missing(value))
        self.assertFalse(is_missing("Delhi"))

    def test_number_coercion(self):
        self.assertEqual(to_number("1,200"), 1200.0)
        self.assertEqual(to_number(" $950 "), 950.0)
        self.assertIsNone(to_number("not a number"))
        self.assertIsNone(to_number(""))


class TestAgents(unittest.TestCase):
    def setUp(self):
        self.records = messy_sample()

    def test_profiler_counts_duplicates_and_missing(self):
        profile = ProfilerAgent().profile(self.records)
        self.assertEqual(profile.row_count, 10)
        self.assertEqual(profile.duplicate_rows, 1)
        self.assertGreaterEqual(sum(profile.missing_per_column.values()), 2)
        self.assertIn("income", profile.numeric_summary)

    def test_cleaner_dedupes_and_coerces_types(self):
        cleaned, actions = CleanerAgent().clean(self.records)
        self.assertEqual(len(cleaned), 9)
        asha = next(r for r in cleaned if r["name"] == "Asha Sharma")
        self.assertEqual(asha["email"], "asha@example.com")
        self.assertEqual(asha["income"], 55000)
        self.assertIsInstance(asha["age"], int)
        self.assertTrue(any("duplicate" in a for a in actions))

    def test_cleaner_fills_missing_with_median_and_mode(self):
        cleaned, _ = CleanerAgent().clean(self.records)
        self.assertTrue(all(not is_missing(v) for row in cleaned for v in row.values()))
        meena = next(r for r in cleaned if r["name"] == "Meena Iyer")
        self.assertIsInstance(meena["age"], (int, float))  # was empty

    def test_outlier_is_flagged_not_deleted(self):
        cleaned, _ = CleanerAgent().clean(self.records)
        big = next(r for r in cleaned if r["name"] == "Big Earner")
        self.assertTrue(big["is_outlier"])
        self.assertEqual(big["income"], 950000)  # kept for a human to judge
        normal = next(r for r in cleaned if r["name"] == "Sara Khan")
        self.assertFalse(normal["is_outlier"])

    def test_validator_catches_bad_email_and_age(self):
        cleaned, _ = CleanerAgent().clean(self.records)
        issues = ValidatorAgent().validate(cleaned)
        self.assertTrue(any("invalid email" in i for i in issues))
        self.assertTrue(any("age 150" in i for i in issues))

    def test_quality_score_improves_after_cleaning(self):
        result = CleaningTeam().run(self.records)
        self.assertGreater(result.report["quality_after"],
                           result.report["quality_before"])
        self.assertLessEqual(result.report["quality_after"], 100)

    def test_team_trace_shows_all_four_agents_in_order(self):
        result = CleaningTeam().run(self.records)
        self.assertEqual([e["agent"] for e in result.trace],
                         ["profiler", "cleaner", "validator", "reporter"])
        self.assertEqual(result.report["rows_before"], 10)
        self.assertEqual(result.report["rows_after"], 9)

    def test_empty_input_scores_zero_and_does_not_crash(self):
        self.assertEqual(quality_score([]), 0.0)
        result = CleaningTeam().run([])
        self.assertEqual(result.cleaned, [])


if __name__ == "__main__":
    unittest.main()
