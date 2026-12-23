import unittest
import numpy as np
import pandas as pd

from src.ensemble import (
    REGIMES,
    HORIZONS,
    load_ensemble_resources,
    label_regime,
    regime_at,
    combine_predictions
)


class EnsembleTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.resources = load_ensemble_resources()

    def test_threshold_count(self):

        self.assertEqual(
            len(self.resources["thresholds"]),
            140
        )

    def test_mase_count(self):

        self.assertEqual(
            len(self.resources["mase_scales"]),
            35
        )

    def test_learned_weight_count(self):

        self.assertEqual(
            len(self.resources["weight_table"]),
            21
        )

    def test_simple_average(self):

        result = combine_predictions(
            [10, 20, 30, 40, 50],
            5,
            "Normal",
            self.resources
        )

        self.assertAlmostEqual(
            result["pred_simple"],
            30.0
        )

    def test_unknown_fallback(self):

        for horizon in HORIZONS:

            result = combine_predictions(
                [10, 20, 30, 40, 50],
                horizon,
                "Bilinmiyor",
                self.resources
            )

            self.assertAlmostEqual(
                result["pred_horizon_aware"],
                result["pred_regime_aware"],
                places=10
            )

    def test_regime_labels(self):

        self.assertEqual(
            label_regime(2.0, 1.0),
            "Ani_Yukselis"
        )

        self.assertEqual(
            label_regime(-2.0, 1.0),
            "Ani_Dusus"
        )

        self.assertEqual(
            label_regime(0.1, 1.0),
            "Normal"
        )

        self.assertEqual(
            label_regime(1.0, 1.0),
            "Normal"
        )

    def test_missing_regime(self):

        self.assertEqual(
            label_regime(np.nan, 1.0),
            "Bilinmiyor"
        )

    def make_data(self):

        return pd.DataFrame({
            "machine_id": "OS_001",
            "timestamp": pd.date_range(
                "2025-01-01",
                periods=20,
                freq="5min",
                tz="UTC"
            ),
            "cpu_original": np.arange(
                20, dtype=float
            ),
            "is_observed": True,
            "cpu_usage": np.arange(
                20, dtype=float
            )
        })

    def test_imputed_exclusion(self):

        data = self.make_data()

        origin = data["timestamp"].iloc[15]

        data.loc[14, "is_observed"] = False

        result = regime_at(
            data,
            origin,
            5,
            self.resources
        )

        self.assertEqual(
            result["observed_regime"],
            "Bilinmiyor"
        )

    def test_future_independence(self):

        data = self.make_data()

        origin = data["timestamp"].iloc[15]

        first = regime_at(
            data,
            origin,
            15,
            self.resources
        )

        data.loc[
            data["timestamp"] > origin,
            "cpu_original"
        ] = 100.0

        second = regime_at(
            data,
            origin,
            15,
            self.resources
        )

        self.assertEqual(first, second)

    def test_all_weight_groups(self):

        for horizon in HORIZONS:

            for regime in REGIMES:

                result = combine_predictions(
                    [12, 12, 12, 12, 12],
                    horizon,
                    regime,
                    self.resources
                )

                for column in (
                    "pred_simple",
                    "pred_weighted",
                    "pred_horizon_aware",
                    "pred_regime_aware"
                ):

                    self.assertAlmostEqual(
                        result[column],
                        12.0,
                        places=10
                    )


if __name__ == "__main__":
    unittest.main()
