"""Behavioral checks for Person 4's handoff and input monitoring."""

import unittest
import importlib.util

import numpy as np
import pandas as pd

from src.monitoring.dataset import KEY, corrupt, rebuild_fields, validate_pair
from src.monitoring.report import archive_reports, monitoring_features, run_comparison
from src.serving.replay import check_changed


def example_frame():
    rows = []
    for query_id in [1, 2]:
        for i in range(40):
            rows.append({
                "query_id": query_id, "query": "blue cotton", "product_id": f"P{i:03}",
                "product_locale": "us", "esci_label": ["E", "S", "C", "I"][i % 4],
                "product_title": f"<b>blue cotton item {i}</b>",
                "product_description": f"Details for item {i}" if i % 4 else None,
                "product_bullet_point": "cotton backup", "product_brand": "Example", "product_color": "blue",
            })
    return rebuild_fields(pd.DataFrame(rows))


class CorruptionTests(unittest.TestCase):
    def setUp(self):
        self.clean = example_frame()

    def test_deterministic_and_invariant_to_input_order(self):
        changed, audit, meta = corrupt(self.clean)
        other, other_audit, other_meta = corrupt(self.clean.sample(frac=1, random_state=73))
        pd.testing.assert_frame_equal(changed, other)
        pd.testing.assert_frame_equal(audit, other_audit)
        self.assertEqual(meta, other_meta)
        self.assertEqual(meta["title_changed_products"], 12)
        self.assertEqual(meta["description_removed_products"], 15)

    def test_same_product_consistent_and_original_unchanged(self):
        original = self.clean.copy(deep=True)
        changed, audit, _ = corrupt(self.clean)
        pd.testing.assert_frame_equal(self.clean, original)
        for column in ["product_title", "product_description"]:
            self.assertLessEqual(changed.groupby("product_id")[column].nunique(dropna=False).max(), 1)
        self.assertTrue(audit.loc[audit.title_changed, "original_title"].ne(
            audit.loc[audit.title_changed, "changed_title"]).all())
        pd.testing.assert_frame_equal(self.clean[KEY + ["query", "esci_label"]], changed[KEY + ["query", "esci_label"]])

    def test_person3_contract_and_rebuilt_fields(self):
        changed, _, meta = corrupt(self.clean)
        counts = check_changed(self.clean, changed)
        self.assertEqual(counts["product_title"]["clean_text_changes"], 24)
        self.assertEqual(counts["product_description"]["clean_text_changes"], 30)
        removed = self.clean.product_description.notna() & changed.product_description.eq("")
        self.assertTrue(changed.loc[removed, "product_description_clean_missing"].all())
        self.assertTrue(changed.loc[removed, "product_description_clean_length"].eq(0).all())
        self.assertTrue(changed.loc[removed, "product_text_source"].eq("bullet_points").all())
        self.assertTrue(changed.loc[removed, "product_text"].str.contains("cotton backup").all())
        self.assertEqual(meta["changes"]["product_description"]["clean_changed_pairs"], 30)

    def test_reject_stale_derived_fields_or_changed_labels(self):
        changed, _, _ = corrupt(self.clean)
        for bad in [changed.assign(esci_label="I"), changed.assign(product_text="stale")]:
            with self.assertRaises(AssertionError):
                validate_pair(self.clean, bad)

    def test_reject_duplicates_inconsistent_products_and_invalid_rates(self):
        for bad in [pd.concat([self.clean, self.clean.iloc[:1]]),
                    self.clean.assign(product_title=[str(i) for i in range(len(self.clean))])]:
            with self.assertRaises(ValueError):
                corrupt(bad)
        for rate in [0, -1, 1.1, np.nan]:
            with self.assertRaises(ValueError):
                corrupt(self.clean, title_fraction=rate)

    def test_labels_do_not_control_selection(self):
        _, audit, _ = corrupt(self.clean)
        _, other_audit, _ = corrupt(self.clean.assign(esci_label="I"))
        pd.testing.assert_frame_equal(audit, other_audit)


class MonitoringTests(unittest.TestCase):
    def test_monitoring_uses_raw_fields_and_empty_text_counts_as_missing(self):
        clean = example_frame()
        current = clean.assign(product_title="kitchen steel pan", product_description="<p> </p>",
                               product_bullet_point="", product_brand="", product_color="",
                               product_text="blue cotton stale", product_description_clean_missing=False)
        features = monitoring_features(current)
        self.assertTrue(features.description_missing.eq("missing").all())
        self.assertTrue(features.query_term_coverage.eq(0).all())
        self.assertTrue(features.product_text_source.eq("title_only").all())

    @unittest.skipUnless(importlib.util.find_spec("evidently"), "Install requirements-person4.txt for Evidently integration")
    def test_identical_data_has_zero_distance_and_changed_description_is_detected(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        reference = monitoring_features(example_frame())
        changed = reference.copy()
        changed["description_missing"] = "missing"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            baseline = run_comparison(reference, reference, root / "same")
            self.assertFalse(any(row["drift_detected"] for row in baseline))
            shifted = run_comparison(reference, changed, root / "shifted")
            self.assertTrue(next(r for r in shifted if r["feature"] == "description_missing")["drift_detected"])
            self.assertGreater((root / "shifted.html").stat().st_size, 1000)
            import zipfile
            archive_path = archive_reports(root)
            try:
                with zipfile.ZipFile(archive_path) as archive:
                    self.assertIsNone(archive.testzip())
                    self.assertIn("reports/shifted.html", archive.namelist())
            finally:
                archive_path.unlink()


if __name__ == "__main__":
    unittest.main()
