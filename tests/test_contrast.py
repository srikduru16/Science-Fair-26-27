import unittest

import numpy as np

from masking.contrast import other_finding_metrics, other_finding_negatives


class ContrastTests(unittest.TestCase):
    def test_overlapping_labels_are_positive_for_each_recorded_finding(self):
        truth = np.array([[0, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1]])
        expected = np.array([[False, False, False], [False, False, True],
                             [True, False, True], [True, True, False]])
        np.testing.assert_array_equal(other_finding_negatives(truth), expected)

    def test_other_finding_auc_excludes_rows_with_no_recorded_target_finding(self):
        truth = np.array([[0, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1]])
        scores = np.array([[0.99, 0.99, 0.99], [0.8, 0.8, 0.1], [0.2, 0.7, 0.2], [0.1, 0.2, 0.8]])
        results = other_finding_metrics(truth, scores)
        self.assertEqual(results["Pneumonia"]["positive_images"], 1)
        self.assertEqual(results["Pneumonia"]["other_finding_negative_images"], 2)
        self.assertEqual(results["Pneumonia"]["roc_auc"], 1.0)


if __name__ == "__main__":
    unittest.main()
