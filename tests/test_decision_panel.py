
import unittest
from pathlib import Path

import pandas as pd

from streamlit.testing.v1 import AppTest

from src.alerts import HORIZONS, PREDICTION_COLUMNS

from src.decision_panel import find_forecast_frame


APP = Path(__file__).resolve().parents[1] / "app.py"


class DecisionPanelTests(unittest.TestCase):

    def test_frame_discovery(self):

        frame = pd.DataFrame({
            "machine_id": ["OS_001"] * 4,
            "timestamp": ["2025-04-01T06:35:00Z"] * 4,
            "tahmin_dakika": list(HORIZONS)
        })

        for column in PREDICTION_COLUMNS.values():
            frame[column] = [10.0, 20.0, 30.0, 40.0]

        result = find_forecast_frame({
            "predictions": frame
        })

        pd.testing.assert_frame_equal(
            result, frame
        )

        self.assertIsNot(result, frame)

    def test_real_decision_panel(self):

        at = AppTest.from_file(
            str(APP),
            default_timeout=120
        ).run()

        self.assertEqual(len(at.exception), 0)

        at.selectbox(
            key="split_selector"
        ).set_value("Test").run(timeout=120)

        self.assertEqual(len(at.exception), 0)

        at.button(
            key="run_forecast"
        ).click().run(timeout=120)

        self.assertEqual(
            len(at.exception),
            0,
            str(at.exception)
        )

        headers = [
            item.value for item in at.header
        ]

        self.assertIn(
            "CPU Kapasite Değerlendirmesi",
            headers
        )

        self.assertIn(
            "Bağımsız Test Performansı",
            headers
        )

        self.assertIn(
            "Tahmin Sonuçlarını İndir",
            headers
        )

        downloads = at.get("download_button")

        self.assertGreaterEqual(
            len(downloads), 1
        )

        at.selectbox(
            key="decision_performance_horizon"
        ).set_value(60).run(timeout=120)

        self.assertEqual(len(at.exception), 0)

        metrics = {
            item.label: item.value
            for item in at.metric
        }

        self.assertIn(
            "LightGBM MAE",
            metrics
        )

        self.assertAlmostEqual(
            float(metrics["LightGBM MAE"]),
            0.843276,
            places=5
        )

    def test_train_no_prediction_panel(self):

        at = AppTest.from_file(
            str(APP),
            default_timeout=120
        ).run()

        at.selectbox(
            key="split_selector"
        ).set_value("Train").run(timeout=120)

        self.assertEqual(len(at.exception), 0)

        headers = [
            item.value for item in at.header
        ]

        self.assertNotIn(
            "CPU Kapasite Değerlendirmesi",
            headers
        )


if __name__ == "__main__":
    unittest.main()
