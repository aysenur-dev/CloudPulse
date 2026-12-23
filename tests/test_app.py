# CLOUDPULSE_179B_TABLE_COMPATIBILITY
# CLOUDPULSE_179B_METRIC_COMPATIBILITY
import unittest
from pathlib import Path

import numpy as np

from streamlit.testing.v1 import AppTest


APP_FILE = (
    Path(__file__).resolve().parents[1] / "app.py"
)


class CloudPulseAppTests(unittest.TestCase):

    def test_initial_screen(self):

        app = AppTest.from_file(
            str(APP_FILE),
            default_timeout=120,
        ).run()

        self.assertEqual(
            len(app.exception), 0
        )

        self.assertEqual(
            app.selectbox(
                key="machine_selector"
            ).value,
            "OS_001",
        )

        self.assertEqual(
            len(
                app.selectbox(
                    key="machine_selector"
                ).options
            ),
            35,
        )

        self.assertEqual(
            len(
                app.selectbox(
                    key="horizon_selector"
                ).options
            ),
            4,
        )


    def test_real_forecast_interaction(self):

        app = AppTest.from_file(
            str(APP_FILE),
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
            len([metric for metric in app.metric if metric.label not in ['5 dakika sonra', '15 dakika sonra', '30 dakika sonra', '60 dakika sonra', 'Toplam model tahmini', 'Aralık dışı tahmin', 'Geçersiz tahmin', 'LightGBM MAE', 'Regime-Aware MAE']]), 4
        )

        self.assertEqual(
            len([table for table in app.dataframe if not ('MAE_sirasi' in table.value.columns or {'sifir_altinda', 'yuz_ustunde', 'aralik_disi', 'gecersiz'}.issubset(table.value.columns))]), 3
        )

        result = app.session_state[
            "forecast_result"
        ]

        self.assertEqual(
            len(result), 4
        )

        self.assertEqual(
            result["tahmin_dakika"].tolist(),
            [5, 15, 30, 60],
        )

        self.assertTrue(
            result["machine_id"].eq("OS_001").all()
        )

        columns = [
            "pred_naive",
            "pred_arima",
            "pred_lightgbm",
            "pred_lstm",
            "pred_patchtst",
            "pred_simple",
            "pred_weighted",
            "pred_horizon_aware",
            "pred_regime_aware",
        ]

        self.assertTrue(
            np.isfinite(
                result[columns].to_numpy(dtype=float)
            ).all()
        )


if __name__ == "__main__":
    unittest.main()
