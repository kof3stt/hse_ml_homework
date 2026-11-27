"""Shared cached resources and small presentation helpers."""

import json
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from ml import BASE, load_artifacts, processed_dataset, read_dataset


@st.cache_resource(show_spinner=False)
def artifacts() -> tuple[Pipeline, SimpleImputer]:
    """Load fitted artifacts once per app process."""
    return load_artifacts()


@st.cache_data(show_spinner=False)
def raw_data(split: str = "train") -> pd.DataFrame:
    """Read and cache the original train or test dataset."""
    return read_dataset(split)


@st.cache_data(show_spinner=False)
def clean_data(split: str = "train") -> pd.DataFrame:
    """Read and cache a dataset processed with the fitted imputer."""
    _, imputer = artifacts()
    return processed_dataset(split, imputer)


@st.cache_data(show_spinner=False)
def saved_metrics() -> dict[str, Any]:
    """Read the metrics recorded in the notebook outputs."""
    return json.loads(
        (BASE / "data/notebook_metrics.json").read_text(encoding="utf-8")
    )


def number(
    value: int | float | np.integer | np.floating, digits: int = 0
) -> str:
    """Format a number using a decimal comma and spaced thousands."""
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")


def table(
    frame: pd.DataFrame, *, alt: str, height: int | str = "auto"
) -> None:
    """Display a responsive table with an accessible description."""
    st.dataframe(
        frame, hide_index=True, width="stretch", height=height, alt=alt
    )


CATEGORY_LABELS = {
    "Diesel": "Дизель",
    "Petrol": "Бензин",
    "CNG": "Метан (CNG)",
    "LPG": "Газ (LPG)",
    "Individual": "Частное лицо",
    "Dealer": "Дилер",
    "Trustmark Dealer": "Сертифицированный дилер",
    "Manual": "Механическая",
    "Automatic": "Автоматическая",
    "First Owner": "Первый владелец",
    "Second Owner": "Второй владелец",
    "Third Owner": "Третий владелец",
    "Fourth & Above Owner": "Четвёртый и далее",
    "Test Drive Car": "Автомобиль для тест-драйва",
}
LABELS = {
    "selling_price": "Цена, ед.",
    "year": "Год выпуска",
    "km_driven": "Пробег, км",
    "mileage": "Эффективность, км/л или км/кг",
    "engine": "Объём, см³",
    "max_power": "Мощность, bhp",
    "torque": "Момент, Н·м",
    "seats": "Места",
    "max_torque_rpm": "Обороты, об/мин",
    "power_per_liter": "Мощность на литр",
    "torque_per_liter": "Момент на литр",
    "year_squared": "Квадрат (год - 2000)",
    "third_owner_or_more": "Третий владелец и далее",
    "name": "Автомобиль",
    "fuel": "Топливо",
    "seller_type": "Продавец",
    "transmission": "Коробка",
    "owner": "Владельцы",
    "brand": "Марка",
    "model": "Модель",
}


def category_label(value: str) -> str:
    """Translate a known category and keep other values verbatim."""
    return CATEGORY_LABELS.get(value, value)


def feature_label(name: str) -> str:
    """Label a raw or encoded feature for display."""
    if name in LABELS:
        return LABELS[name]
    for prefix in [
        "seller_type",
        "transmission",
        "owner",
        "fuel",
        "brand",
        "model",
        "seats",
    ]:
        if name.startswith(prefix + "_"):
            value = name[len(prefix) + 1 :]
            return f"{LABELS[prefix]}: {CATEGORY_LABELS.get(value, value)}"
    return name


def show_result(result: pd.DataFrame) -> None:
    """Display the prediction or validation error for a single row."""
    row = result.iloc[0]
    if row.autovalue_status == "Ошибка":
        st.error(row.autovalue_message, title="Проверьте характеристики")
        return
    with st.container(key="result"):
        st.caption(str(row["name"]))
        st.metric(
            "Оценочная стоимость, ед. датасета",
            number(row.autovalue_prediction),
        )
        st.caption(
            "Прогноз для введённых характеристик. Это ориентир по учебной "
            "выборке, а не актуальная рыночная оценка."
        )
    if row.autovalue_message:
        st.warning(row.autovalue_message, title="Что учесть в результате")
