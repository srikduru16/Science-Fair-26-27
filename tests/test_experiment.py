import unittest

import numpy as np

from masking.data import add_artifact, apply_margin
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


if __name__ == "__main__":
    unittest.main()
