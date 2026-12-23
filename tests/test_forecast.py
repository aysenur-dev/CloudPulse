import unittest
import numpy as np
import pandas as pd

from src.forecast import (
    features_at,
    deep_input,
    arima_forecast
)

from src.models import FEATURE_NAMES


class ForecastTests(unittest.TestCase):

    def setUp(self):

        values = np.arange(
            300, dtype=float
        ) / 10

        self.data = pd.DataFrame({
            "machine_id": "OS_001",
            "timestamp": pd.date_range(
                "2025-01-01",
                periods=300,
                freq="5min",
                tz="UTC"
            ),
            "cpu_usage": values,
            "is_observed": True,
            "is_imputed": False,
            "was_missing": False,
            "veri_bolumu": "Test"
        })

        self.origin = self.data[
            "timestamp"
        ].iloc[288]

    def test_feature_count(self):

        features, _ = features_at(
            self.data,
            self.origin
        )

        self.assertEqual(features.shape, (1, 35))

    def test_feature_order(self):

        features, _ = features_at(
            self.data,
            self.origin
        )

        self.assertEqual(
            tuple(features.columns),
            FEATURE_NAMES
        )

    def test_lag_features(self):

        features, _ = features_at(
            self.data,
            self.origin
        )

        self.assertAlmostEqual(
            float(features["lag_1"].iloc[0]),
            28.7,
            places=5
        )

        self.assertEqual(
            features["lag_288"].iloc[0], 0
        )

    def test_rolling_statistics(self):

        features, _ = features_at(
            self.data,
            self.origin
        )

        expected = np.std(
            [28.6, 28.7, 28.8],
            ddof=0
        )

        self.assertAlmostEqual(
            float(features["rolling_std_3"].iloc[0]),
            expected,
            places=6
        )

    def test_missing_counts(self):

        frame = self.data.copy()

        frame.loc[280, "was_missing"] = True

        features, _ = features_at(
            frame,
            self.origin
        )

        self.assertEqual(
            features["missing_count_24"].iloc[0], 1
        )

    def test_future_independence(self):

        first, _ = features_at(
            self.data,
            self.origin
        )

        changed = self.data.copy()

        changed.loc[
            changed["timestamp"] > self.origin,
            "cpu_usage"
        ] = 99.0

        second, _ = features_at(
            changed,
            self.origin
        )

        pd.testing.assert_frame_equal(
            first, second
        )

    def test_missing_history_rejected(self):

        changed = self.data.copy()

        changed.loc[200, "cpu_usage"] = np.nan

        with self.assertRaises(ValueError):

            features_at(
                changed,
                self.origin
            )

    def test_unobserved_origin_rejected(self):

        changed = self.data.copy()

        changed.loc[288, "is_observed"] = False

        with self.assertRaises(ValueError):

            features_at(
                changed,
                self.origin
            )

    def test_deep_input(self):

        _, history = features_at(
            self.data,
            self.origin
        )

        x, machine = deep_input(history)

        self.assertEqual(
            tuple(x.shape), (1, 24, 2)
        )

        self.assertEqual(
            machine.item(), 0
        )

    def test_arima_recursion(self):

        result = arima_forecast(
            current=2.0,
            previous=1.0,
            intercept=1.0,
            phi1=0.5,
            phi2=0.2,
            steps=2
        )

        self.assertAlmostEqual(
            result, 2.5
        )


if __name__ == "__main__":
    unittest.main()
