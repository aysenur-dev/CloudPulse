import unittest
import pandas as pd

from src.data_loader import (
    MACHINE_IDS,
    SPLITS,
    HISTORY_SLOTS,
    validate_machine,
    validate_split,
    verified_source,
    load_machine_data,
    history_until,
    load_test_reference,
    load_test_performance,
)


class DataLoaderTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.data = load_machine_data("OS_001")

        cls.origin = cls.data[
            "timestamp"
        ].iloc[70000]

    def test_machine_count(self):

        self.assertEqual(len(MACHINE_IDS), 35)
        self.assertEqual(len(set(MACHINE_IDS)), 35)

    def test_invalid_machine(self):

        with self.assertRaises(ValueError):
            validate_machine("OS_999")

    def test_invalid_split(self):

        with self.assertRaises(ValueError):
            validate_split("Unknown")

    def test_source_integrity(self):

        for split in SPLITS:
            self.assertTrue(
                verified_source(
                    f"data:{split}"
                ).is_file()
            )

    def test_split_counts(self):

        counts = self.data.groupby(
            "veri_bolumu",
            observed=True
        ).size().to_dict()

        self.assertEqual(counts["Train"], 61902)
        self.assertEqual(counts["Validation"], 20634)
        self.assertEqual(counts["Test"], 20634)

    def test_total_slots(self):

        self.assertEqual(len(self.data), 103170)

    def test_chronology(self):

        self.assertFalse(
            self.data["timestamp"].duplicated().any()
        )

        self.assertTrue(
            self.data["timestamp"]
            .diff().dropna()
            .eq(pd.Timedelta(minutes=5)).all()
        )

    def test_real_targets(self):

        eligible = self.data[
            "target_eligible"
        ].astype(bool)

        observed = self.data[
            "is_observed"
        ].astype(bool)

        self.assertFalse(
            (eligible & ~observed).any()
        )

    def test_history_window(self):

        window = history_until(
            self.data,
            self.origin
        )

        self.assertEqual(
            len(window),
            HISTORY_SLOTS
        )

    def test_no_future_data(self):

        window = history_until(
            self.data,
            self.origin
        )

        self.assertTrue(
            window["timestamp"]
            .le(self.origin).all()
        )

        self.assertEqual(
            window["timestamp"].iloc[-1],
            self.origin
        )

    def test_test_reference(self):

        for horizon in (5, 15, 30, 60):

            reference = load_test_reference(
                "OS_001",
                horizon
            )

            self.assertGreater(len(reference), 0)

            self.assertTrue(
                reference["machine_id"]
                .eq("OS_001").all()
            )

    def test_test_performance(self):

        performance = load_test_performance()

        self.assertEqual(
            len(performance), 36
        )


if __name__ == "__main__":
    unittest.main()
