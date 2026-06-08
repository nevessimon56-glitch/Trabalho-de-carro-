import unittest

import pandas as pd

from car_price_model import (
    BRAND_COLUMN,
    CITY_COLUMN,
    CONDITION_COLUMN,
    ENGINE_COLUMN,
    MAINTENANCE_COLUMN,
    MILEAGE_COLUMN,
    MODEL_COLUMN,
    PRICE_COLUMN,
    YEAR_COLUMN,
    build_projection_table,
    build_vehicle,
    coefficient_table,
    format_brl,
    generate_demo_dataset,
    normalize_car_dataframe,
    prediction_interval,
    train_model,
)


class CarPriceModelTest(unittest.TestCase):
    def test_demo_dataset_has_complete_vehicle_columns(self):
        data = generate_demo_dataset(seed=7)

        self.assertGreaterEqual(len(data), 300)
        for column in [
            YEAR_COLUMN,
            BRAND_COLUMN,
            MODEL_COLUMN,
            MILEAGE_COLUMN,
            CONDITION_COLUMN,
            ENGINE_COLUMN,
            CITY_COLUMN,
            MAINTENANCE_COLUMN,
            PRICE_COLUMN,
        ]:
            self.assertIn(column, data.columns)
        self.assertTrue(data[YEAR_COLUMN].between(2002, 2025).all())
        self.assertTrue((data[PRICE_COLUMN] > 0).all())

    def test_model_uses_more_than_year_for_prediction(self):
        artifacts = train_model(generate_demo_dataset(seed=11))
        basic_vehicle = build_vehicle(2022, "Toyota", "Corolla", 45_000, "Bom", "1.6", "Sao Paulo", "Parcial")
        premium_vehicle = build_vehicle(2022, "Jeep", "Commander", 20_000, "Excelente", "2.0", "Curitiba", "Completo")
        weak_vehicle = build_vehicle(2022, "Renault", "Kwid", 120_000, "Regular", "1.0", "Salvador", "Sem comprovacao")

        basic_prediction, _, _ = prediction_interval(artifacts, basic_vehicle)
        premium_prediction, _, _ = prediction_interval(artifacts, premium_vehicle)
        weak_prediction, _, _ = prediction_interval(artifacts, weak_vehicle)

        self.assertGreater(artifacts.metrics["r2"], 0.90)
        self.assertGreater(premium_prediction, basic_prediction)
        self.assertGreater(basic_prediction, weak_prediction)
        self.assertGreater(artifacts.year_effect, 1_000)
        self.assertLess(artifacts.mileage_effect, 0)

    def test_normalize_accepts_aliases_and_fills_optional_defaults(self):
        data = pd.DataFrame(
            {
                "year": [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025],
                "price": [80_000, 86_000, 94_000, 101_000, 112_000, 124_000, 136_000, 150_000],
                "km": [90_000, 80_000, 70_000, 60_000, 50_000, 40_000, 30_000, 20_000],
                "brand": ["Toyota"] * 8,
                "model": ["Corolla"] * 8,
            }
        )

        normalized = normalize_car_dataframe(data)

        self.assertIn(MILEAGE_COLUMN, normalized.columns)
        self.assertIn(CONDITION_COLUMN, normalized.columns)
        self.assertEqual(normalized[BRAND_COLUMN].iloc[0], "Toyota")
        self.assertEqual(normalized[MODEL_COLUMN].iloc[0], "Corolla")
        self.assertEqual(normalized[CONDITION_COLUMN].iloc[0], "Bom")

    def test_projection_table_contains_prediction_range(self):
        artifacts = train_model(generate_demo_dataset(seed=5))
        vehicle = build_vehicle(2021, "Honda", "Civic", 55_000, "Muito bom", "2.0", "Sao Paulo", "Completo")
        table = build_projection_table(artifacts, [2020, 2021], vehicle)

        self.assertEqual(len(table), 2)
        self.assertIn(MILEAGE_COLUMN, table.columns)
        self.assertTrue((table["faixa_min"] <= table["previsao"]).all())
        self.assertTrue((table["faixa_max"] >= table["previsao"]).all())

    def test_coefficient_table_and_currency_format(self):
        artifacts = train_model(generate_demo_dataset(seed=3))
        table = coefficient_table(artifacts, limit=5)

        self.assertEqual(len(table), 5)
        self.assertIn("variavel", table.columns)
        self.assertEqual(format_brl(123456.7), "R$ 123.456,70")


if __name__ == "__main__":
    unittest.main()
