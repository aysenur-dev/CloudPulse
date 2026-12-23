"""Configuration and integrity unit tests."""

import unittest

from src.settings import (
    load_config,
    load_sources,
    resolve_data_path,
    source_path
)

from src.integrity import verify_all_sources


class ConfigurationTests(unittest.TestCase):

    def test_config(self):

        config = load_config()

        self.assertEqual(config["model_count"], 9)

        self.assertEqual(
            config["forecast_horizons_minutes"],
            [5, 15, 30, 60]
        )

        self.assertEqual(
            len(config["server_ids"]), 35
        )

    def test_source_count(self):

        self.assertEqual(
            len(load_sources()), 24
        )

    def test_absolute_path_rejected(self):

        with self.assertRaises(ValueError):

            resolve_data_path("/unauthorized/path")

    def test_path_traversal_rejected(self):

        with self.assertRaises(ValueError):

            resolve_data_path("../unauthorized.txt")

    def test_unknown_source(self):

        with self.assertRaises(KeyError):

            source_path("unknown_source")

    def test_source_integrity(self):

        results = verify_all_sources()

        self.assertEqual(len(results), 24)

        self.assertTrue(
            all(r["verified"] for r in results)
        )


if __name__ == "__main__":

    unittest.main()
