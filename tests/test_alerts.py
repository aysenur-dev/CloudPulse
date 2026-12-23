
import unittest
import io

import numpy as np
import pandas as pd

from src.alerts import (
    HORIZONS,
    PREDICTION_COLUMNS,
    classify_cpu,
    capacity_message,
    build_capacity_alerts,
    out_of_range_report,
    export_predictions_csv,
    prepare_performance_table,
)


class AlertTests(unittest.TestCase):

    def setUp(self):

        self.predictions = pd.DataFrame({
            "machine_id": ["OS_001"] * 4,
            "timestamp": ["2025-04-01T06:35:00Z"] * 4,
            "tahmin_dakika": list(HORIZONS),
            "mevcut_cpu": [35.0] * 4,
        })

        for column in PREDICTION_COLUMNS.values():
            self.predictions[column] = [
                35.0, 55.0, 85.0, 95.0
            ]

    def test_normal_cpu(self):
        self.assertEqual(classify_cpu(0), "Normal")
        self.assertEqual(classify_cpu(49.99), "Normal")

    def test_threshold_boundaries(self):
        self.assertEqual(classify_cpu(50), "Orta Yuk")
        self.assertEqual(classify_cpu(80), "Yuksek Yuk")
        self.assertEqual(classify_cpu(90), "Kritik Yuk")
        self.assertEqual(classify_cpu(100), "Kritik Yuk")

    def test_invalid_values(self):
        self.assertEqual(classify_cpu(np.nan), "Gecersiz")
        self.assertEqual(classify_cpu(np.inf), "Gecersiz")
        self.assertEqual(classify_cpu(None), "Gecersiz")

    def test_physical_range(self):
        self.assertEqual(classify_cpu(-1), "Aralik Disi")
        self.assertEqual(classify_cpu(101), "Aralik Disi")

    def test_four_horizon_alerts(self):

        result = build_capacity_alerts(self.predictions)

        self.assertEqual(
            list(result["kapasite_durumu"]),
            [
                "Normal",
                "Orta Yuk",
                "Yuksek Yuk",
                "Kritik Yuk",
            ]
        )

    def test_predictions_not_modified(self):

        before = self.predictions.copy(deep=True)

        build_capacity_alerts(self.predictions)
        out_of_range_report(self.predictions)
        export_predictions_csv(self.predictions)

        pd.testing.assert_frame_equal(
            before, self.predictions
        )

    def test_out_of_range_report(self):

        self.predictions.loc[0, "pred_patchtst"] = -2
        self.predictions.loc[1, "pred_patchtst"] = 102

        result = out_of_range_report(self.predictions)

        row = result[
            result["model"] == "PatchTST"
        ].iloc[0]

        self.assertEqual(len(result), 9)
        self.assertEqual(row["aralik_disi"], 2)

    def test_csv_export(self):

        content = export_predictions_csv(self.predictions)

        restored = pd.read_csv(io.BytesIO(content))

        self.assertEqual(len(restored), 4)

        for column in PREDICTION_COLUMNS.values():
            self.assertIn(column, restored.columns)

        self.assertEqual(
            restored["pred_lightgbm"].tolist(),
            [35.0, 55.0, 85.0, 95.0]
        )

    def test_future_target_not_exported(self):

        self.predictions["y_true"] = 99
        self.predictions["realized_regime"] = "Normal"

        content = export_predictions_csv(self.predictions)

        restored = pd.read_csv(io.BytesIO(content))

        self.assertNotIn("y_true", restored.columns)
        self.assertNotIn("realized_regime", restored.columns)

    def test_performance_selection_fixed(self):

        performance = pd.DataFrame({
            "model": list(PREDICTION_COLUMNS),
            "tahmin_dakika": [5] * 9,
            "MAE": np.arange(1, 10),
            "RMSE": np.arange(2, 11),
            "MASE": np.arange(1, 10) / 10,
        })

        result = prepare_performance_table(performance, 5)

        selected = result[
            result["sabit_secilen_model"]
        ]

        self.assertEqual(len(result), 9)
        self.assertEqual(len(selected), 1)

        self.assertEqual(
            selected.iloc[0]["model"], "LightGBM"
        )


if __name__ == "__main__":
    unittest.main()
