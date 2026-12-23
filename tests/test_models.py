import unittest
import numpy as np
import torch

from src.models import (
    BASE_MODEL_FILES,
    ENSEMBLE_FILES,
    FEATURE_NAMES,
    HORIZONS,
    model_path,
    load_base_models,
    naive_forecast,
    synthetic_deep_input,
    synthetic_lightgbm_input
)


class ModelLoadingTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.models = load_base_models()

    def test_model_count(self):

        self.assertEqual(
            len(self.models), 5
        )

    def test_naive_forecast(self):

        result = naive_forecast([10.0, 20.0])

        expected = np.array([
            [10.0, 10.0, 10.0, 10.0],
            [20.0, 20.0, 20.0, 20.0]
        ])

        np.testing.assert_array_equal(
            result, expected
        )

    def test_arima_machine_count(self):

        self.assertEqual(
            len(self.models["ARIMA"]), 35
        )

    def test_arima_stationarity(self):

        arima = self.models["ARIMA"]

        self.assertTrue(
            arima["spektral_yaricap"].lt(1).all()
        )

    def test_lightgbm_horizons(self):

        self.assertEqual(
            set(self.models["LightGBM"]),
            set(HORIZONS)
        )

    def test_lightgbm_features(self):

        for model in self.models["LightGBM"].values():

            self.assertEqual(
                tuple(model.feature_name()),
                FEATURE_NAMES
            )

    def test_lightgbm_categories(self):

        for model in self.models["LightGBM"].values():

            self.assertEqual(
                len(model.pandas_categorical[0]), 35
            )

    def test_lstm_parameters(self):

        count = sum(
            p.numel()
            for p in self.models["LSTM"].parameters()
        )

        self.assertEqual(count, 4156)

    def test_patchtst_parameters(self):

        count = sum(
            p.numel()
            for p in self.models["PatchTST"].parameters()
        )

        self.assertEqual(count, 10316)

    def test_deep_eval_mode(self):

        for name in ("LSTM", "PatchTST"):

            model = self.models[name]

            self.assertFalse(model.training)

            self.assertTrue(
                all(
                    not p.requires_grad
                    for p in model.parameters()
                )
            )

    def test_synthetic_predictions(self):

        x, machines = synthetic_deep_input()

        with torch.inference_mode():

            for name in ("LSTM", "PatchTST"):

                result = self.models[name](
                    x, machines
                )

                self.assertEqual(
                    tuple(result.shape), (2, 4)
                )

                self.assertTrue(
                    torch.isfinite(result).all().item()
                )

        for model in self.models["LightGBM"].values():

            frame = synthetic_lightgbm_input(model)

            result = model.predict(
                frame,
                num_threads=2
            )

            self.assertEqual(
                tuple(result.shape), (2,)
            )

            self.assertTrue(
                np.isfinite(result).all()
            )

    def test_source_integrity(self):

        for filename in (
            BASE_MODEL_FILES + ENSEMBLE_FILES
        ):

            self.assertTrue(
                model_path(filename).is_file()
            )


if __name__ == "__main__":
    unittest.main()
