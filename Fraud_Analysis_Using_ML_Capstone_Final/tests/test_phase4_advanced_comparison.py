import unittest
import numpy as np
from src.phase4_advanced_comparison import _assert_finite_matrix, _best_f1_threshold, _metrics, _safe_cluster_metrics

class AdvancedComparisonTests(unittest.TestCase):
    def test_finite_matrix_guard_accepts_valid_values(self):
        _assert_finite_matrix("test_matrix", np.array([[0.0, 1.0], [-2.0, 3.0]]))

    def test_finite_matrix_guard_rejects_nan_and_infinity(self):
        with self.assertRaisesRegex(ValueError, "2 NaN or infinite values"):
            _assert_finite_matrix("test_matrix", np.array([[np.nan, 1.0], [np.inf, 2.0]]))

    def test_validation_threshold_is_probability(self):
        y=np.array([0,0,1,1,1,0])
        scores=np.array([0.05,0.20,0.55,0.80,0.90,0.30])
        threshold=_best_f1_threshold(y,scores)
        self.assertGreaterEqual(threshold,0.0)
        self.assertLessEqual(threshold,1.0)

    def test_confusion_counts_reconcile(self):
        y=np.array([0,0,1,1])
        scores=np.array([0.1,0.8,0.7,0.2])
        result=_metrics(y,scores,0.5)
        total=sum(result[k] for k in ["true_negative","false_positive","false_negative","true_positive"])
        self.assertEqual(total,len(y))

    def test_cluster_metric_records_prediction_capability(self):
        X=np.array([[0.0],[0.1],[4.0],[4.1]])
        labels=np.array([0,0,1,1])
        result=_safe_cluster_metrics("test",X,labels,4,True)
        self.assertTrue(result["native_full_population_assignment"])
        self.assertEqual(result["cluster_count_excluding_noise"],2)

if __name__=="__main__":
    unittest.main()
