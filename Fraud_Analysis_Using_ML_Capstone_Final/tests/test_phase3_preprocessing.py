import unittest
import numpy as np
import pandas as pd

from src.phase3_preprocessing import (
    _strictly_prior_count,
    _assert_finite_matrix,
    create_chronological_splits,
)


class TestPhase3Preprocessing(unittest.TestCase):

    def test_finite_matrix_guard_accepts_valid_values(self):
        _assert_finite_matrix(np.array([[0.0, 1.0], [-1.0, 2.0]]), "test")

    def test_finite_matrix_guard_rejects_nan_and_infinity(self):
        with self.assertRaisesRegex(ValueError, "NaN=1, Inf=1"):
            _assert_finite_matrix(np.array([[0.0, np.nan], [np.inf, 1.0]]), "test")

    def test_historical_count_uses_only_strictly_earlier_timestamps(self):
        sample = pd.DataFrame({
            "device_id": ["device_a", "device_a", "device_a", "device_b", "device_a"],
            "purchase_time": pd.to_datetime([
                "2015-01-01 10:00:00",
                "2015-01-01 10:00:00",
                "2015-01-01 11:00:00",
                "2015-01-01 10:00:00",
                "2015-01-01 12:00:00",
            ])
        })

        counts = _strictly_prior_count(
            sample, "device_id", "device_prior_transaction_count"
        )

        self.assertEqual(counts.tolist(), [0, 0, 2, 0, 3])

    def test_chronological_split_preserves_time_order(self):
        sample = pd.DataFrame({
            "purchase_time": pd.date_range("2015-01-01", periods=20, freq="D"),
            "class": [0, 1] * 10,
        })

        train, validation, test = create_chronological_splits(sample)

        self.assertEqual(len(train), 14)
        self.assertEqual(len(validation), 3)
        self.assertEqual(len(test), 3)
        self.assertLessEqual(train["purchase_time"].max(), validation["purchase_time"].min())
        self.assertLessEqual(validation["purchase_time"].max(), test["purchase_time"].min())


if __name__ == "__main__":
    unittest.main()
