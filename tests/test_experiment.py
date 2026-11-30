from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from masking.data import LABELS, add_artifact, apply_margin, fresh_patient_pools
from masking.experiment import compare


class ExperimentTests(unittest.TestCase):
    def test_dilation_and_artifact_share_the_same_base_mask(self):
        mask = np.zeros((100, 100), dtype=bool)
        mask[20:80, 30:70] = True
        image = np.full(mask.shape, 0.5)
        marked, eligible = add_artifact(image, mask)
        self.assertTrue(eligible)
        np.testing.assert_array_equal(marked[mask], image[mask])
        ten_percent = apply_margin(mask, 10)
        self.assertTrue(ten_percent[50, 26])
        self.assertFalse(ten_percent[50, 25])
        self.assertTrue(apply_margin(mask, "unmasked").all())
        self.assertTrue(np.any(marked[apply_margin(mask, 25)] != image[apply_margin(mask, 25)]))

    def test_boundary_targets_must_both_pass(self):
        baseline = {"roc_auc": {"Effusion": 0.8, "Cardiomegaly": 0.8}, "mean_artifact_shift": 0.1}
        sufficient = {"roc_auc": {"Effusion": 0.78, "Cardiomegaly": 0.79}, "mean_artifact_shift": 0.005}
        result = compare({"unmasked": baseline, "5": sufficient})
        self.assertTrue(result["5"]["meets_targets"])
        weak = {**sufficient, "roc_auc": {"Effusion": 0.77, "Cardiomegaly": 0.70}}
        self.assertFalse(compare({"unmasked": baseline, "5": weak})["5"]["meets_targets"])

    def test_near_zero_baseline_cannot_support_suppression_claim(self):
        result = {"roc_auc": {"Effusion": 0.75, "Cardiomegaly": 0.8}, "mean_artifact_shift": 0.0001}
        table = compare({"unmasked": result, "0": {**result, "mean_artifact_shift": 0}})
        self.assertIsNone(table["0"]["relative_artifact_suppression"])
        self.assertFalse(table["0"]["meets_targets"])

    def test_classification_only_report_has_no_artifact_measurement(self):
        baseline = {"roc_auc": {"Effusion": 0.7, "Cardiomegaly": 0.6}, "mean_artifact_shift": None}
        result = compare({"unmasked": baseline})["unmasked"]
        self.assertIsNone(result["relative_artifact_suppression"])
        self.assertFalse(result["meets_targets"])

    def test_fresh_validation_and_test_exclude_prior_patients(self):
        # Each patient has an image with all three labels and an image with none.
        frame = pd.DataFrame(
            [{"patient": str(patient), **dict.fromkeys(LABELS, positive)}
             for patient in range(20) for positive in (0, 1)]
        )
        with tempfile.TemporaryDirectory() as directory:
            prior = Path(directory) / "pilot.csv"
            prior.write_text("patient\n0\n1\n2\n3\n")
            pools = fresh_patient_pools(frame, prior, seed=42, min_positive_patients=3)
            with self.assertRaisesRegex(ValueError, "Too few fresh positive patients"):
                fresh_patient_pools(frame, prior, seed=42, min_positive_patients=9)

        training, validation, test = (set(pool.patient) for pool in pools)
        self.assertTrue({"0", "1", "2", "3"} <= training)
        self.assertTrue(training.isdisjoint(validation | test) and validation.isdisjoint(test))
        self.assertEqual(len(training | validation | test), 20)
        for pool in pools:
            self.assertTrue((pool.groupby("patient")[list(LABELS)].max().sum() >= 3).all())


if __name__ == "__main__":
    unittest.main()
