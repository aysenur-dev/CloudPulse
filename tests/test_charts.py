import unittest

from pathlib import Path

import numpy as np
import pandas as pd

from streamlit.testing.v1 import AppTest

from src.charts import (
    PREDICTION_COLUMNS,
    WEIGHT_COLUMNS,
    history_forecast_figure,
    model_comparison_figure,
    regime_weights_figure,
)


class ChartTests(unittest.TestCase):

    def setUp(self):

        self.origin = pd.Timestamp(
            "2025-04-01 12:00:00",
            tz="UTC",
        )

        times = pd.date_range(
            end=self.origin + pd.Timedelta(hours=1),
            periods=301,
            freq="5min",
        )

        self.data = pd.DataFrame({
            "timestamp": times,
            "cpu_usage": np.full(len(times), 20.0),
            "is_observed": True,
            "is_imputed": False,
            "target_eligible": True,
        })

        self.data.loc[
            10, "is_observed"
        ] = False

        self.data.loc[
            10, "is_imputed"
        ] = True

        self.data.loc[
            10, "target_eligible"
        ] = False

        self.result = pd.DataFrame({
            "tahmin_dakika": [5, 15, 30, 60],
            "hedef_zamani": [
                self.origin + pd.Timedelta(minutes=h)
                for h in [5, 15, 30, 60]
            ],
        })

        for col in PREDICTION_COLUMNS.values():

            self.result[col] = [
                21.0, 22.0, 23.0, 24.0
            ]

        for col in WEIGHT_COLUMNS.values():

            self.result[col] = 0.2


    def test_history_excludes_future(self):

        fig = history_forecast_figure(
            self.data,
            self.origin,
            self.result,
            show_actual=False,
        )

        times = pd.to_datetime(
            fig.data[0].x,
            utc=True,
        )

        self.assertEqual(len(times), 289)

        self.assertTrue(
            (times <= self.origin).all()
        )


    def test_imputed_separate(self):

        fig = history_forecast_figure(
            self.data,
            self.origin,
            self.result,
        )

        self.assertEqual(
            len(fig.data[1].x), 1
        )

        self.assertTrue(
            pd.isna(fig.data[0].y[10])
        )


    def test_four_forecast_points(self):

        fig = history_forecast_figure(
            self.data,
            self.origin,
            self.result,
            selected_models=["LightGBM"],
            show_actual=False,
        )

        self.assertEqual(
            len(fig.data[2].x), 4
        )

        self.assertEqual(
            fig.data[2].mode,
            "markers",
        )


    def test_actual_display_only(self):

        first_target = self.result.loc[
            0, "hedef_zamani"
        ]

        self.data.loc[
            self.data["timestamp"].eq(first_target),
            "target_eligible"
        ] = False

        fig = history_forecast_figure(
            self.data,
            self.origin,
            self.result,
            selected_models=["LightGBM"],
            show_actual=True,
        )

        self.assertEqual(
            len(fig.data[-1].x), 3
        )

        np.testing.assert_array_equal(
            fig.data[2].y,
            self.result["pred_lightgbm"].to_numpy(),
        )


    def test_nine_model_bars(self):

        fig = model_comparison_figure(
            self.result.iloc[0]
        )

        self.assertEqual(
            len(fig.data[0].x), 9
        )

        self.assertEqual(
            len(fig.data[0].y), 9
        )


    def test_five_weights(self):

        fig = regime_weights_figure(
            self.result.iloc[0]
        )

        self.assertEqual(
            len(fig.data[0].values), 5
        )

        self.assertAlmostEqual(
            sum(fig.data[0].values),
            100.0,
        )


class ChartAppTests(unittest.TestCase):

    def test_real_app_charts(self):

        path = (
            Path(__file__).resolve().parents[1]
            / "app.py"
        )

        app = AppTest.from_file(
            str(path),
            default_timeout=120,
        ).run()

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

        self.assertEqual(
            len(app.get("plotly_chart")), 3
        )

        self.assertEqual(
            len(
                app.session_state["forecast_result"]
            ),
            4,
        )


if __name__ == "__main__":

    unittest.main()
