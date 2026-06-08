"""Utilities for a Streamlit car price prediction demo.

The app intentionally trains a simple Linear Regression model using only the
manufacturing year. Extra dataset columns are kept for storytelling in the UI,
but they are not used as predictive features.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

try:
    from sklearn.metrics import root_mean_squared_error
except ImportError:  # pragma: no cover - compatibility with older sklearn
    from sklearn.metrics import mean_squared_error

    def root_mean_squared_error(y_true, y_pred):
        return float(mean_squared_error(y_true, y_pred) ** 0.5)


YEAR_COLUMN = "ano"
PRICE_COLUMN = "preco"
REFERENCE_YEAR = 2026


@dataclass(frozen=True)
class ModelArtifacts:
    """Bundle with everything the app needs after training."""

    model: LinearRegression
    data: pd.DataFrame
    metrics: dict[str, float]
    residual_std: float

    @property
    def slope(self) -> float:
        return float(self.model.coef_[0])

    @property
    def intercept(self) -> float:
        return float(self.model.intercept_)


def generate_demo_dataset(seed: int = 42) -> pd.DataFrame:
    """Create a realistic synthetic dataset for the classroom activity."""

    rng = np.random.default_rng(seed)
    brands = [
        "Toyota",
        "Honda",
        "Chevrolet",
        "Volkswagen",
        "Hyundai",
        "Fiat",
        "Jeep",
        "Renault",
    ]
    conditions = ["Excelente", "Muito bom", "Bom", "Regular"]
    rows: list[dict[str, object]] = []

    for year in range(2001, 2026):
        cars_in_year = int(rng.integers(8, 16))
        age = REFERENCE_YEAR - year

        # Prices decline with age, with a slightly steeper drop after 12 years.
        expected_price = 185_000 - (age * 5_700) - (max(age - 12, 0) * 1_200)
        noise_scale = 6_500 + (age * 280)

        for _ in range(cars_in_year):
            condition = str(rng.choice(conditions, p=[0.18, 0.34, 0.34, 0.14]))
            condition_adjustment = {
                "Excelente": 9_000,
                "Muito bom": 3_500,
                "Bom": -1_500,
                "Regular": -8_000,
            }[condition]
            mileage = max(5_000, int(rng.normal(age * 13_500, 18_000)))
            mileage_adjustment = -max(mileage - 80_000, 0) * 0.08
            price = expected_price + condition_adjustment + mileage_adjustment
            price += float(rng.normal(0, noise_scale))

            rows.append(
                {
                    YEAR_COLUMN: year,
                    PRICE_COLUMN: round(float(np.clip(price, 11_000, 220_000)), 2),
                    "marca": str(rng.choice(brands)),
                    "quilometragem": mileage,
                    "estado": condition,
                }
            )

    return pd.DataFrame(rows).sort_values(YEAR_COLUMN).reset_index(drop=True)


def normalize_car_dataframe(data: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize user-provided car data.

    Accepted aliases make CSV uploads friendlier while the internal model stays
    predictable: it always uses columns named ``ano`` and ``preco``.
    """

    aliases = {
        "year": YEAR_COLUMN,
        "ano_fabricacao": YEAR_COLUMN,
        "ano de fabricacao": YEAR_COLUMN,
        "ano de fabricação": YEAR_COLUMN,
        "price": PRICE_COLUMN,
        "valor": PRICE_COLUMN,
        "preço": PRICE_COLUMN,
        "preco_brl": PRICE_COLUMN,
    }

    normalized_columns = {}
    for column in data.columns:
        key = str(column).strip().lower()
        normalized_columns[column] = aliases.get(key, key)

    normalized = data.rename(columns=normalized_columns).copy()
    required = {YEAR_COLUMN, PRICE_COLUMN}
    missing = required.difference(normalized.columns)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"O CSV precisa conter as colunas: {missing_text}.")

    normalized[YEAR_COLUMN] = pd.to_numeric(normalized[YEAR_COLUMN], errors="coerce")
    normalized[PRICE_COLUMN] = pd.to_numeric(normalized[PRICE_COLUMN], errors="coerce")
    normalized = normalized.dropna(subset=[YEAR_COLUMN, PRICE_COLUMN])

    normalized[YEAR_COLUMN] = normalized[YEAR_COLUMN].round().astype(int)
    normalized[PRICE_COLUMN] = normalized[PRICE_COLUMN].astype(float)
    normalized = normalized[
        normalized[YEAR_COLUMN].between(1950, REFERENCE_YEAR + 1)
        & (normalized[PRICE_COLUMN] > 0)
    ]

    if len(normalized) < 8:
        raise ValueError("Use pelo menos 8 carros válidos para treinar o modelo.")

    return normalized.sort_values(YEAR_COLUMN).reset_index(drop=True)


def train_model(data: pd.DataFrame) -> ModelArtifacts:
    """Train a Linear Regression model and compute interpretable metrics."""

    normalized = normalize_car_dataframe(data)
    x = normalized[[YEAR_COLUMN]].to_numpy(dtype=float)
    y = normalized[PRICE_COLUMN].to_numpy(dtype=float)

    model = LinearRegression()
    model.fit(x, y)
    predictions = model.predict(x)
    residuals = y - predictions
    residual_std = float(np.std(residuals, ddof=1))

    metrics = {
        "r2": float(r2_score(y, predictions)),
        "mae": float(mean_absolute_error(y, predictions)),
        "rmse": float(root_mean_squared_error(y, predictions)),
        "linhas": float(len(normalized)),
        "ano_min": float(normalized[YEAR_COLUMN].min()),
        "ano_max": float(normalized[YEAR_COLUMN].max()),
        "preco_medio": float(normalized[PRICE_COLUMN].mean()),
        "preco_min": float(normalized[PRICE_COLUMN].min()),
        "preco_max": float(normalized[PRICE_COLUMN].max()),
    }

    return ModelArtifacts(
        model=model,
        data=normalized,
        metrics=metrics,
        residual_std=residual_std,
    )


def predict_price(artifacts: ModelArtifacts, year: int | float) -> float:
    """Predict a car price for a manufacturing year."""

    return float(artifacts.model.predict(np.array([[float(year)]], dtype=float))[0])


def prediction_interval(
    artifacts: ModelArtifacts,
    year: int | float,
    deviations: float = 1.15,
) -> tuple[float, float, float]:
    """Return prediction and a simple residual-based expected range."""

    prediction = predict_price(artifacts, year)
    margin = max(artifacts.residual_std * deviations, 1_000)
    lower = max(0.0, prediction - margin)
    upper = prediction + margin
    return prediction, lower, upper


def build_projection_table(
    artifacts: ModelArtifacts,
    years: Iterable[int],
) -> pd.DataFrame:
    """Build a projection table for one or more years."""

    records = []
    for year in years:
        prediction, lower, upper = prediction_interval(artifacts, year)
        records.append(
            {
                YEAR_COLUMN: int(year),
                "previsao": round(prediction, 2),
                "faixa_min": round(lower, 2),
                "faixa_max": round(upper, 2),
            }
        )
    return pd.DataFrame(records)


def format_brl(value: float) -> str:
    """Format a number as Brazilian Real without requiring system locales."""

    formatted = f"{value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"R$ {formatted}"
