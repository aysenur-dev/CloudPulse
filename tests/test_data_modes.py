import unittest

from pathlib import Path

import pandas as pd

from streamlit.testing.v1 import AppTest

from src.history_view import training_history


APP_FILE = (
    Path(__file__).resolve().parents[1]
    / "app.py"
)


class HistoryModeTests(unittest.TestCase):

    def test_train_history_has_no_future(self):

        origin = pd.Timestamp(
            "2024-06-01 12:00:00",
            tz="UTC",
        )

        times = pd.date_range(
            end=origin + pd.Timedelta(minutes=5),
            periods=290,
            freq="5min",
        )

        df = pd.DataFrame({
            "timestamp": times,
            "cpu_usage": 15.0,
            "is_observed": True,
            "is_imputed": False,
            "veri_bolumu": "Train",
        })

        fig, history, summary = training_history(
            df,
            origin,
        )

        self.assertEqual(len(history), 289)

        self.assertTrue(
            history["timestamp"].le(origin).all()
        )

        self.assertEqual(
            summary["observed"], 289
        )


    def test_train_history_excludes_other_splits(self):

        origin = pd.Timestamp(
            "2024-12-24 17:05:00",
            tz="UTC",
        )

        df = pd.DataFrame({
            "timestamp": [
                origin - pd.Timedelta(minutes=5),
                origin,
            ],
            "cpu_usage": [10.0, 12.0],
            "is_observed": [True, True],
            "is_imputed": [False, False],
            "veri_bolumu": [
                "Train", "Validation"
            ],
        })

        fig, history, summary = training_history(
            df,
            origin,
        )

        self.assertEqual(len(history), 1)

        self.assertTrue(
            history["veri_bolumu"].eq("Train").all()
        )


class DataModeAppTests(unittest.TestCase):

    def test_default_test_mode(self):

        app = AppTest.from_file(
            str(APP_FILE),
            default_timeout=120,
        ).run()

        self.assertEqual(
            len(app.exception), 0
        )

        self.assertEqual(
            app.selectbox(
                key="split_selector"
            ).value,
            "Test",
        )


    def test_train_history_mode(self):

        app = AppTest.from_file(
            str(APP_FILE),
            default_timeout=120,
        ).run()

        app.selectbox(
            key="split_selector"
        ).select("Train").run(timeout=120)

        self.assertEqual(
            len(app.exception), 0
        )

        self.assertEqual(
            len(app.error), 0
        )

        self.assertEqual(
            len(app.get("plotly_chart")), 1
        )

        self.assertEqual(
            len(app.metric), 3
        )

        self.assertEqual(
            len(app.dataframe), 0
        )


    def test_validation_forecast_mode(self):

        app = AppTest.from_file(
            str(APP_FILE),
            default_timeout=120,
        ).run()

        app.selectbox(
            key="split_selector"
        ).select("Validation").run(timeout=120)

        self.assertEqual(
            len(app.exception), 0
        )

        app.button(
            key="run_forecast"
        ).click().run(timeout=120)

        self.assertEqual(
            len(app.exception), 0
        )

        self.assertEqual(
            len(app.error), 0
        )

        result = app.session_state[
            "forecast_result"
        ]

        self.assertEqual(len(result), 4)

        self.assertTrue(
            result["veri_bolumu"]
            .eq("Validation").all()
        )

        targets = pd.to_datetime(
            result["hedef_zamani"],
            utc=True,
        )

        self.assertTrue(
            targets.le(
                pd.Timestamp(
                    "2025-03-06 08:30:00",
                    tz="UTC",
                )
            ).all()
        )

        self.assertEqual(
            len(app.get("plotly_chart")), 3
        )


if __name__ == "__main__":

    unittest.main()
