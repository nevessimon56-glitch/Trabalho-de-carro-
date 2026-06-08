import unittest

import pandas as pd

from car_price_model import (
    PRICE_COLUMN,
    YEAR_COLUMN,
    build_projection_table,
    format_brl,
    generate_demo_dataset,
    normalize_car_dataframe,
    prediction_interval,
    train_model,
)


class CarPriceModelTest(unittest.TestCase):
    def test_demo_dataset_has_expected_shape_and_columns(self):
        data = generate_demo_dataset(seed=7)

        self.assertGreaterEqual(len(data), 200)
        self.assertIn(YEAR_COLUMN, data.columns)
        self.assertIn(PRICE_COLUMN, data.columns)
        self.assertTrue(data[YEAR_COLUMN].between(2001, 2025).all())
        self.assertTrue((data[PRICE_COLUMN] > 0).all())

    def test_model_learns_positive_year_relationship(self):
        artifacts = train_model(generate_demo_dataset(seed=11))
        older_prediction, _, _ = prediction_interval(artifacts, 2008)
        newer_prediction, _, _ = prediction_interval(artifacts, 2024)

        self.assertGreater(artifacts.slope, 1_000)
        self.assertGreater(newer_prediction, older_prediction)
        self.assertGreater(artifacts.metrics["r2"], 0.85)

    def test_normalize_accepts_common_column_aliases(self):
        data = pd.DataFrame(
            {
                "year": [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025],
                "price": [80_000, 86_000, 94_000, 101_000, 112_000, 124_000, 136_000, 150_000],
            }
        )

        normalized = normalize_car_dataframe(data)

        self.assertEqual(list(normalized.columns), [YEAR_COLUMN, PRICE_COLUMN])
        self.assertEqual(normalized[YEAR_COLUMN].iloc[0], 2018)

    def test_projection_table_contains_prediction_range(self):
        artifacts = train_model(generate_demo_dataset(seed=5))
        table = build_projection_table(artifacts, [2020, 2021])

        self.assertEqual(len(table), 2)
        self.assertTrue((table["faixa_min"] <= table["previsao"]).all())
        self.assertTrue((table["faixa_max"] >= table["previsao"]).all())

    def test_format_brl_uses_brazilian_number_style(self):
        self.assertEqual(format_brl(123456.7), "R$ 123.456,70")


if __name__ == "__main__":
    unittest.main()
