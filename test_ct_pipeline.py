"""Synthetic software checks only; none of these tests measure medical accuracy."""
import argparse
import json
from pathlib import Path
import tempfile
import types
import unittest

import numpy as np
import pandas as pd
import ct_pipeline as c

HERE = Path(__file__).resolve().parent


def cohort(n=200):
    rows = []
    for patient in range(n):
        for z in range(3):
            image = f"im_{patient}_{z}"
            positive = int(patient % 2 == 0 and z == 1)
            rows.append({"image_id": image, "patient_id": f"p{patient}",
                "study_id": f"study{patient}", "series_id": f"series{patient}",
                "path": f"/research/example/{image}.dcm", "z": z * 5.0,
                "nx": 0.0, "ny": 0.0, "nz": 1.0,
                **{f"iop_{i}": value for i, value in enumerate([1, 0, 0, 0, 1, 0])},
                **{label: int(positive and label in ["any", "subdural"]) for label in c.LABELS}})
    return c.connect_neighbors(pd.DataFrame(rows))[0]


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=HERE)
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def labels_file(self, conflict=False, missing=False):
        rows = [{"ID": f"ID_example_{label}", "Label": int(label in ["any", "subdural"])}
                for label in c.LABELS]
        if missing:
            rows.pop()
        else:
            rows.append({**rows[0], "Label": 0 if conflict else rows[0]["Label"]})
        path = self.root / "labels.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        return path

    def test_exact_duplicates_are_removed(self):
        wide, n = c.load_labels(self.labels_file())
        self.assertEqual(n, 1)
        self.assertEqual(wide.image_id[0], "ID_example")
        self.assertEqual(wide["any"][0], 1)

    def test_conflicting_duplicates_fail(self):
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            c.load_labels(self.labels_file(conflict=True))

    def test_missing_labels_fail(self):
        with self.assertRaises(ValueError):
            c.load_labels(self.labels_file(missing=True))

    def test_hu_transform_and_windows(self):
        x = c.window_hu(np.array([[500, 520, 540, 600]]), 2.0, -1000)
        np.testing.assert_allclose(x[0], [[0, 0.5, 1, 1]])
        self.assertEqual(x.shape, (3, 1, 4))
        with self.assertRaises(ValueError):
            c.window_hu(np.zeros((2, 2)), 0, -1000)

    def test_padding_preserves_aspect_ratio(self):
        x = c.pad_resize(np.ones((3, 2, 4), np.float32), 4)
        self.assertEqual(x.shape, (3, 4, 4))
        np.testing.assert_equal(x[:, 0], 0)
        np.testing.assert_equal(x[:, 1:3], 1)
        np.testing.assert_equal(x[:, 3], 0)

    def test_header_projection_not_filename_or_instance(self):
        ds = types.SimpleNamespace(PatientID="p1", StudyInstanceUID="s1", SeriesInstanceUID="r1",
            ImagePositionPatient=[8, 2, 7], ImageOrientationPatient=[1, 0, 0, 0, 0, 1],
            RescaleSlope=1, RescaleIntercept=-1024, Modality="CT", PhotometricInterpretation="MONOCHROME2")
        result = c.header_geometry(ds)
        self.assertAlmostEqual(result["z"], -2.0)
        ds.PatientID = ""
        with self.assertRaisesRegex(ValueError, "missing_required"):
            c.header_geometry(ds)

    def test_neighbor_order_and_boundary_replication(self):
        frame = cohort(2).sample(frac=1, random_state=8)
        linked, excluded = c.connect_neighbors(frame)
        rows = linked[linked.patient_id == "p0"].set_index("image_id")
        self.assertEqual(rows.loc["im_0_1", "previous_id"], "im_0_0")
        self.assertEqual(rows.loc["im_0_1", "next_id"], "im_0_2")
        self.assertEqual(rows.loc["im_0_0", "previous_id"], "im_0_0")
        self.assertEqual(rows.loc["im_0_2", "next_id"], "im_0_2")
        self.assertEqual(excluded, [])

    def test_large_gap_replicates_center(self):
        frame = cohort(2)
        frame.loc[frame.image_id == "im_0_2", "z"] = 30
        linked, _ = c.connect_neighbors(frame)
        rows = linked.set_index("image_id")
        self.assertEqual(rows.loc["im_0_1", "next_id"], "im_0_1")
        self.assertEqual(rows.loc["im_0_2", "previous_id"], "im_0_2")

    def test_duplicate_positions_exclude_entire_series(self):
        frame = cohort(2)
        frame.loc[frame.image_id == "im_0_2", "z"] = 5
        linked, excluded = c.connect_neighbors(frame)
        self.assertEqual(set(linked.patient_id), {"p1"})
        self.assertEqual(len(excluded), 3)

    def test_same_normal_opposing_inplane_orientation_is_excluded(self):
        frame = cohort(2)
        for i, value in enumerate([-1, 0, 0, 0, -1, 0]):
            frame.loc[frame.image_id == "im_0_1", f"iop_{i}"] = value
        linked, excluded = c.connect_neighbors(frame)
        self.assertEqual(set(linked.patient_id), {"p1"})
        self.assertEqual(len(excluded), 3)

    def test_patient_splits_are_disjoint_and_reproducible(self):
        a = c.split_patients(cohort(), 2026)
        b = c.split_patients(cohort(), 2026)
        np.testing.assert_array_equal(a.split.to_numpy(), b.split.to_numpy())
        self.assertEqual(a.groupby("patient_id").split.nunique().max(), 1)
        self.assertEqual(set(a.split), set(c.SPLITS))
        counts = a.drop_duplicates("patient_id").split.value_counts()
        self.assertEqual(counts.to_dict(), {"train": 130, "val": 30, "cal": 20, "test": 20})

    def test_cross_patient_neighbor_rejected(self):
        frame = c.split_patients(cohort(), 2026)
        frame.loc[0, "next_id"] = "im_1_0"
        with self.assertRaisesRegex(ValueError, "Neighbor crosses"):
            c.validate_manifest(frame)

    def test_threshold_and_ties(self):
        y = np.r_[np.ones(20), np.zeros(20)]
        p = np.r_[np.linspace(0.1, 1, 20), np.linspace(0, 0.8, 20)]
        threshold = c.sensitivity_threshold(y, p, .95)
        self.assertAlmostEqual(c.operating_metrics(y, p, threshold)["sensitivity"], .95)
        self.assertIsNone(c.sensitivity_threshold([0, 0], [.2, .1], .95))
        self.assertEqual(c.operating_metrics([1, 1, 0], [.5, .5, .1], .5)["sensitivity"], 1)

    def test_absent_class_metrics_are_explicit(self):
        metrics = c.binary_metrics(np.zeros(3), [.1, .2, .3])
        self.assertIsNone(metrics["average_precision"])
        self.assertIsNone(metrics["auroc"])
        self.assertTrue(np.isfinite(metrics["log_loss"]))

    def test_patient_bootstrap_paired_identical_is_zero(self):
        frame = pd.DataFrame({"patient_id": np.repeat(np.arange(10), 3),
                              "y_any": np.tile([0, 0, 1], 10), "p_any": np.tile([.1, .2, .8], 10)})
        result = c.cluster_bootstrap_ap(frame, 60, 7, frame.p_any.to_numpy())
        self.assertEqual(result["lower"], 0)
        self.assertEqual(result["upper"], 0)
        self.assertEqual(result["valid_resamples"], 60)

    def test_stress_is_reproducible_and_nested(self):
        for i in range(30):
            self.assertFalse(c.missing_neighbor(str(i), "previous", 0, 7))
            self.assertTrue(c.missing_neighbor(str(i), "next", 1, 7))
            self.assertEqual(c.missing_neighbor(str(i), "next", .5, 7),
                             c.missing_neighbor(str(i), "next", .5, 7))
            if c.missing_neighbor(str(i), "next", .25, 7):
                self.assertTrue(c.missing_neighbor(str(i), "next", .5, 7))

    def test_fallback_audit_counts_natural_and_added_replacements(self):
        frame = cohort(2)
        clean = c.neighbor_fallback_audit(frame, "context", 0, 7)
        full = c.neighbor_fallback_audit(frame, "context", 1, 7)
        self.assertEqual(clean["potential_neighbor_positions"], 12)
        self.assertEqual(clean["natural_center_replication_positions"], 4)
        self.assertEqual(clean["additional_valid_neighbor_replacements"], 0)
        self.assertAlmostEqual(clean["final_fallback_rate"], 1/3)
        self.assertEqual(full["natural_center_replication_positions"], 4)
        self.assertEqual(full["additional_valid_neighbor_replacements"], 8)
        self.assertEqual(full["final_center_replication_positions"], 12)
        self.assertEqual(full["final_fallback_rate"], 1)
        repeated = c.neighbor_fallback_audit(frame, "repeated", 0, 7)
        self.assertFalse(repeated["applicable_to_model_inputs"])
        self.assertIsNone(repeated["final_fallback_rate"])

    def test_operating_point_reports_support_and_descriptive_warning(self):
        result = c.operating_metrics([1, 1, 0], [.8, .6, .1], .5)
        self.assertEqual(result["support"], {"total_cases": 3, "positive_cases": 2, "negative_cases": 1})
        self.assertEqual(len(result["low_support_warnings"]), 2)
        absent = c.operating_metrics([0, 0], [.1, .2], None)
        self.assertEqual(absent["support"]["positive_cases"], 0)
        self.assertIsNone(absent["sensitivity"])

    def predictions_file(self, split, prefix, patients=12):
        labels = np.tile([0, 1], patients)
        frame = pd.DataFrame({"image_id": [f"{prefix}i{x}" for x in range(len(labels))],
            "patient_id": np.repeat([f"{prefix}p{x}" for x in range(patients)], 2),
            "study_id": np.repeat([f"{prefix}s{x}" for x in range(patients)], 2), "split": split})
        for label in c.LABELS:
            frame["y_"+label], frame["p_"+label] = labels, labels*.7+.1
        path = self.root / (prefix+".csv")
        frame.to_csv(path, index=False)
        c.write_json(str(path)+".json", {"manifest_sha256": "synthetic-manifest", "checkpoint_sha256": "synthetic-model",
            "predictions_sha256": c.file_hash(path), "split": split, "mode": "context",
            "missing_neighbor_probability": 0, "train_prevalence": {x: .5 for x in c.LABELS}})
        return path

    def test_full_evaluation_and_integrity_check(self):
        test = self.predictions_file("test", "test")
        cal = self.predictions_file("cal", "cal")
        out = self.root / "evaluation"
        args = argparse.Namespace(predictions=test, calibration_predictions=cal, compare_predictions=test,
            output=out, target_sensitivity=.95, bootstrap=30, seed=9)
        c.evaluate(args)
        report = json.loads((out / "metrics.json").read_text())
        self.assertEqual(report["metrics"]["any"]["average_precision"], 1)
        self.assertEqual(report["paired_comparison"]["ap_difference"], 0)
        test.write_text(test.read_text().replace("0.1", "0.2"))
        with self.assertRaisesRegex(ValueError, "provenance"):
            c.load_predictions(test, "test")


if __name__ == "__main__":
    unittest.main(verbosity=2)
