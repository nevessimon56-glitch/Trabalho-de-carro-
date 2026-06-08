"""Machine Learning helpers for the car price Streamlit application.

The project still uses Linear Regression, but now in a multivariate form:
the model considers manufacturing year, mileage, brand, model, condition,
engine, city and maintenance history.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

try:
    from sklearn.metrics import root_mean_squared_error
except ImportError:  # pragma: no cover - compatibility with older sklearn
    from sklearn.metrics import mean_squared_error

    def root_mean_squared_error(y_true, y_pred):
        return float(mean_squared_error(y_true, y_pred) ** 0.5)


YEAR_COLUMN = "ano"
PRICE_COLUMN = "preco"
MILEAGE_COLUMN = "quilometragem"
BRAND_COLUMN = "marca"
MODEL_COLUMN = "modelo"
CONDITION_COLUMN = "estado"
ENGINE_COLUMN = "motor"
CITY_COLUMN = "cidade"
MAINTENANCE_COLUMN = "historico_manutencao"
REFERENCE_YEAR = 2026

NUMERIC_FEATURES = [YEAR_COLUMN, MILEAGE_COLUMN]
CATEGORICAL_FEATURES = [
    BRAND_COLUMN,
    MODEL_COLUMN,
    CONDITION_COLUMN,
    ENGINE_COLUMN,
    CITY_COLUMN,
    MAINTENANCE_COLUMN,
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

BRAND_MODELS = {
    "Toyota": ["Corolla", "Yaris", "Hilux"],
    "Honda": ["Civic", "City", "HR-V"],
    "Chevrolet": ["Onix", "Tracker", "Cruze"],
    "Volkswagen": ["Gol", "Polo", "T-Cross"],
    "Hyundai": ["HB20", "Creta", "Tucson"],
    "Fiat": ["Argo", "Pulse", "Toro"],
    "Jeep": ["Renegade", "Compass", "Commander"],
    "Renault": ["Kwid", "Sandero", "Duster"],
}
CONDITIONS = ["Excelente", "Muito bom", "Bom", "Regular"]
ENGINES = ["1.0", "1.4", "1.6", "2.0", "Hibrido"]
CITIES = ["Sao Paulo", "Rio de Janeiro", "Belo Horizonte", "Curitiba", "Salvador"]
MAINTENANCE_HISTORY = ["Completo", "Parcial", "Sem comprovacao"]


@dataclass(frozen=True)
class ModelArtifacts:
    """Bundle with trained model, normalized data and quality metrics."""

    model: Pipeline
    data: pd.DataFrame
    metrics: dict[str, float]
    residual_std: float

    @property
    def year_effect(self) -> float:
        """Approximate price change for one newer manufacturing year."""

        return _coefficient_for(self.model, YEAR_COLUMN)

    @property
    def mileage_effect(self) -> float:
        """Approximate price change for one additional kilometer."""

        return _coefficient_for(self.model, MILEAGE_COLUMN)

    @property
    def intercept(self) -> float:
        linear_model = self.model.named_steps["regressor"]
        return float(linear_model.intercept_)


def generate_demo_dataset(seed: int = 42) -> pd.DataFrame:
    """Create a realistic synthetic dataset for the classroom activity."""

    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []

    brand_adjustment = {
        "Toyota": 10_000,
        "Honda": 8_500,
        "Chevrolet": -2_500,
        "Volkswagen": 1_500,
        "Hyundai": 2_000,
        "Fiat": -4_500,
        "Jeep": 18_000,
        "Renault": -7_000,
    }
    model_adjustment = {
        "Hilux": 46_000,
        "Commander": 44_000,
        "Compass": 31_000,
        "Toro": 23_000,
        "HR-V": 18_000,
        "Creta": 16_000,
        "Tracker": 14_000,
        "T-Cross": 15_000,
        "Corolla": 20_000,
        "Civic": 18_000,
        "Cruze": 11_000,
        "Tucson": 9_000,
        "Pulse": 8_000,
        "Duster": 5_500,
        "Polo": 3_500,
        "City": 3_000,
        "Yaris": 1_500,
        "HB20": -1_000,
        "Onix": -2_000,
        "Argo": -5_000,
        "Gol": -6_000,
        "Sandero": -8_000,
        "Kwid": -14_000,
        "Renegade": 19_000,
    }
    condition_adjustment = {
        "Excelente": 11_000,
        "Muito bom": 4_500,
        "Bom": -1_500,
        "Regular": -10_000,
    }
    engine_adjustment = {
        "1.0": -7_000,
        "1.4": -2_000,
        "1.6": 3_500,
        "2.0": 12_000,
        "Hibrido": 22_000,
    }
    city_adjustment = {
        "Sao Paulo": 5_000,
        "Rio de Janeiro": 1_500,
        "Belo Horizonte": 2_000,
        "Curitiba": 3_500,
        "Salvador": -2_000,
    }
    maintenance_adjustment = {
        "Completo": 8_000,
        "Parcial": 1_500,
        "Sem comprovacao": -9_000,
    }

    for year in range(2002, 2026):
        age = REFERENCE_YEAR - year
        cars_in_year = int(rng.integers(14, 24))

        for _ in range(cars_in_year):
            brand = str(rng.choice(list(BRAND_MODELS)))
            model = str(rng.choice(BRAND_MODELS[brand]))
            condition = str(rng.choice(CONDITIONS, p=[0.18, 0.34, 0.34, 0.14]))
            engine = str(rng.choice(ENGINES, p=[0.34, 0.12, 0.27, 0.20, 0.07]))
            city = str(rng.choice(CITIES))
            maintenance = str(rng.choice(MAINTENANCE_HISTORY, p=[0.48, 0.37, 0.15]))
            mileage = max(3_000, int(rng.normal(age * 12_800, 16_000)))

            expected_price = 62_000 + (year - 2002) * 5_700
            expected_price += brand_adjustment[brand]
            expected_price += model_adjustment[model]
            expected_price += condition_adjustment[condition]
            expected_price += engine_adjustment[engine]
            expected_price += city_adjustment[city]
            expected_price += maintenance_adjustment[maintenance]
            expected_price -= mileage * 0.115
            expected_price -= max(age - 12, 0) * 1_100

            noise = float(rng.normal(0, 5_500 + age * 180))
            price = round(float(np.clip(expected_price + noise, 13_000, 260_000)), 2)

            rows.append(
                {
                    YEAR_COLUMN: year,
                    BRAND_COLUMN: brand,
                    MODEL_COLUMN: model,
                    MILEAGE_COLUMN: mileage,
                    CONDITION_COLUMN: condition,
                    ENGINE_COLUMN: engine,
                    CITY_COLUMN: city,
                    MAINTENANCE_COLUMN: maintenance,
                    PRICE_COLUMN: price,
                }
            )

    return pd.DataFrame(rows).sort_values([YEAR_COLUMN, BRAND_COLUMN]).reset_index(drop=True)


def normalize_car_dataframe(data: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize user-provided car data.

    Only ``ano`` and ``preco`` are mandatory for a CSV. Missing descriptive
    fields receive safe defaults so the app still works with simple classroom
    datasets, while complete CSV files use all available information.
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
        "km": MILEAGE_COLUMN,
        "kilometragem": MILEAGE_COLUMN,
        "quilometros": MILEAGE_COLUMN,
        "quilômetros": MILEAGE_COLUMN,
        "brand": BRAND_COLUMN,
        "modelo_carro": MODEL_COLUMN,
        "model": MODEL_COLUMN,
        "condicao": CONDITION_COLUMN,
        "condição": CONDITION_COLUMN,
        "condition": CONDITION_COLUMN,
        "engine": ENGINE_COLUMN,
        "motorizacao": ENGINE_COLUMN,
        "motorização": ENGINE_COLUMN,
        "city": CITY_COLUMN,
        "localizacao": CITY_COLUMN,
        "localização": CITY_COLUMN,
        "manutencao": MAINTENANCE_COLUMN,
        "manutenção": MAINTENANCE_COLUMN,
        "historico": MAINTENANCE_COLUMN,
        "histórico": MAINTENANCE_COLUMN,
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

    estimated_age = (REFERENCE_YEAR - normalized[YEAR_COLUMN]).clip(lower=0)
    defaults = {
        MILEAGE_COLUMN: estimated_age * 12_000,
        BRAND_COLUMN: "Generica",
        MODEL_COLUMN: "Padrao",
        CONDITION_COLUMN: "Bom",
        ENGINE_COLUMN: "1.0",
        CITY_COLUMN: "Sao Paulo",
        MAINTENANCE_COLUMN: "Parcial",
    }

    for column, default in defaults.items():
        if column not in normalized:
            normalized[column] = default

    normalized[MILEAGE_COLUMN] = pd.to_numeric(normalized[MILEAGE_COLUMN], errors="coerce")
    normalized[MILEAGE_COLUMN] = normalized[MILEAGE_COLUMN].fillna(estimated_age * 12_000)
    normalized[MILEAGE_COLUMN] = normalized[MILEAGE_COLUMN].clip(lower=0).round().astype(int)

    for column in CATEGORICAL_FEATURES:
        normalized[column] = normalized[column].fillna(defaults[column]).astype(str).str.strip()
        normalized[column] = normalized[column].replace("", defaults[column])

    normalized = normalized[
        normalized[YEAR_COLUMN].between(1950, REFERENCE_YEAR + 1)
        & (normalized[PRICE_COLUMN] > 0)
    ]

    if len(normalized) < 8:
        raise ValueError("Use pelo menos 8 carros válidos para treinar o modelo.")

    ordered_columns = FEATURE_COLUMNS + [PRICE_COLUMN]
    extra_columns = [column for column in normalized.columns if column not in ordered_columns]
    return normalized[ordered_columns + extra_columns].sort_values(YEAR_COLUMN).reset_index(drop=True)


def train_model(data: pd.DataFrame) -> ModelArtifacts:
    """Train a multivariate Linear Regression model."""

    normalized = normalize_car_dataframe(data)
    x = normalized[FEATURE_COLUMNS]
    y = normalized[PRICE_COLUMN].to_numpy(dtype=float)

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        verbose_feature_names_out=False,
    )
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )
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
        "km_medio": float(normalized[MILEAGE_COLUMN].mean()),
    }

    return ModelArtifacts(
        model=model,
        data=normalized,
        metrics=metrics,
        residual_std=residual_std,
    )


def build_vehicle(
    year: int,
    brand: str,
    model: str,
    mileage: int,
    condition: str,
    engine: str,
    city: str,
    maintenance: str,
) -> dict[str, object]:
    """Create a prediction-ready vehicle dictionary."""

    return {
        YEAR_COLUMN: int(year),
        BRAND_COLUMN: brand,
        MODEL_COLUMN: model,
        MILEAGE_COLUMN: int(mileage),
        CONDITION_COLUMN: condition,
        ENGINE_COLUMN: engine,
        CITY_COLUMN: city,
        MAINTENANCE_COLUMN: maintenance,
    }


def vehicle_to_frame(vehicle: Mapping[str, object]) -> pd.DataFrame:
    """Convert one vehicle mapping to a feature DataFrame."""

    year = int(float(vehicle.get(YEAR_COLUMN, 2020)))
    mileage = int(float(vehicle.get(MILEAGE_COLUMN, max(0, (REFERENCE_YEAR - year) * 12_000))))
    row = {
        YEAR_COLUMN: year,
        MILEAGE_COLUMN: max(0, mileage),
        BRAND_COLUMN: str(vehicle.get(BRAND_COLUMN, "Generica") or "Generica").strip(),
        MODEL_COLUMN: str(vehicle.get(MODEL_COLUMN, "Padrao") or "Padrao").strip(),
        CONDITION_COLUMN: str(vehicle.get(CONDITION_COLUMN, "Bom") or "Bom").strip(),
        ENGINE_COLUMN: str(vehicle.get(ENGINE_COLUMN, "1.0") or "1.0").strip(),
        CITY_COLUMN: str(vehicle.get(CITY_COLUMN, "Sao Paulo") or "Sao Paulo").strip(),
        MAINTENANCE_COLUMN: str(vehicle.get(MAINTENANCE_COLUMN, "Parcial") or "Parcial").strip(),
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def predict_price(artifacts: ModelArtifacts, vehicle: Mapping[str, object] | int | float) -> float:
    """Predict a car price for a complete vehicle profile."""

    if isinstance(vehicle, (int, float)):
        vehicle = build_vehicle(
            year=int(vehicle),
            brand="Generica",
            model="Padrao",
            mileage=max(0, (REFERENCE_YEAR - int(vehicle)) * 12_000),
            condition="Bom",
            engine="1.0",
            city="Sao Paulo",
            maintenance="Parcial",
        )
    frame = vehicle_to_frame(vehicle)
    return float(artifacts.model.predict(frame)[0])


def prediction_interval(
    artifacts: ModelArtifacts,
    vehicle: Mapping[str, object] | int | float,
    deviations: float = 1.15,
) -> tuple[float, float, float]:
    """Return prediction and a residual-based expected range."""

    prediction = predict_price(artifacts, vehicle)
    margin = max(artifacts.residual_std * deviations, 1_000)
    lower = max(0.0, prediction - margin)
    upper = prediction + margin
    return prediction, lower, upper


def build_projection_table(
    artifacts: ModelArtifacts,
    years: Iterable[int],
    base_vehicle: Mapping[str, object] | None = None,
) -> pd.DataFrame:
    """Build a projection table varying the year for a fixed vehicle profile."""

    if base_vehicle is None:
        base_vehicle = build_vehicle(2020, "Toyota", "Corolla", 70_000, "Bom", "1.6", "Sao Paulo", "Parcial")

    records = []
    base_mileage = int(base_vehicle.get(MILEAGE_COLUMN, 70_000))
    base_year = int(base_vehicle.get(YEAR_COLUMN, 2020))

    for year in years:
        vehicle = dict(base_vehicle)
        vehicle[YEAR_COLUMN] = int(year)
        vehicle[MILEAGE_COLUMN] = max(0, base_mileage + (base_year - int(year)) * 12_000)
        prediction, lower, upper = prediction_interval(artifacts, vehicle)
        records.append(
            {
                YEAR_COLUMN: int(year),
                MILEAGE_COLUMN: int(vehicle[MILEAGE_COLUMN]),
                "previsao": round(prediction, 2),
                "faixa_min": round(lower, 2),
                "faixa_max": round(upper, 2),
            }
        )
    return pd.DataFrame(records)


def coefficient_table(artifacts: ModelArtifacts, limit: int = 12) -> pd.DataFrame:
    """Return the strongest absolute coefficients for explanation."""

    preprocessor = artifacts.model.named_steps["preprocessor"]
    regressor = artifacts.model.named_steps["regressor"]
    feature_names = preprocessor.get_feature_names_out()
    coefficients = pd.DataFrame(
        {
            "variavel": feature_names,
            "coeficiente": regressor.coef_,
            "impacto_abs": np.abs(regressor.coef_),
        }
    )
    return (
        coefficients.sort_values("impacto_abs", ascending=False)
        .drop(columns="impacto_abs")
        .head(limit)
        .reset_index(drop=True)
    )


def options_from_data(data: pd.DataFrame, column: str) -> list[str]:
    """Return sorted unique options with a fallback for the Streamlit widgets."""

    if column not in data:
        return []
    return sorted(str(value) for value in data[column].dropna().unique())


def models_for_brand(data: pd.DataFrame, brand: str) -> list[str]:
    """Return model names available for a brand."""

    if BRAND_COLUMN not in data or MODEL_COLUMN not in data:
        return []
    filtered = data[data[BRAND_COLUMN] == brand][MODEL_COLUMN]
    return sorted(str(value) for value in filtered.dropna().unique())


def format_brl(value: float) -> str:
    """Format a number as Brazilian Real without requiring system locales."""

    formatted = f"{value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"R$ {formatted}"


def _coefficient_for(model: Pipeline, feature_name: str) -> float:
    preprocessor = model.named_steps["preprocessor"]
    regressor = model.named_steps["regressor"]
    feature_names = list(preprocessor.get_feature_names_out())
    if feature_name not in feature_names:
        return 0.0
    return float(regressor.coef_[feature_names.index(feature_name)])
