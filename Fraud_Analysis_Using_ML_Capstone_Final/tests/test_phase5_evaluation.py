import unittest
import numpy as np
from src.phase5_evaluation import _metrics, _population_stability_index

class Phase5EvaluationTests(unittest.TestCase):
    def test_confusion_counts_reconcile(self):
        y=np.array([0,0,1,1])
        scores=np.array([0.1,0.8,0.7,0.2])
        result=_metrics(y,scores,0.5)
        total=sum(result[k] for k in ["true_negative","false_positive","false_negative","true_positive"])
        self.assertEqual(total,len(y))

    def test_identical_distribution_has_zero_psi(self):
        values=np.array([1,2,2,3,4,4,4],dtype=float)
        self.assertAlmostEqual(_population_stability_index(values,values),0.0,places=8)

if __name__=="__main__":
    unittest.main()
