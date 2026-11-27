"""Collect vehicle details and display a single prediction."""

from decimal import Decimal

import pandas as pd
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from ml import InputError, csv_bytes, predict_rows, short_model_name
from ui import CATEGORY_LABELS, artifacts, clean_data, show_result, table


def choose_vehicle(reference: pd.DataFrame) -> str:
    """Choose a known brand and model or enter an original listing name."""
    with st.container(border=True, key="manual_vehicle"):
        if st.checkbox("Ввести название из объявления", key="manual_custom"):
            return st.text_input(
                "Марка и модель",
                value="Maruti Swift Dzire VDI",
                key="manual_name",
                help=(
                    "Например, Land Rover Range Rover Evoque или BMW 3 Series."
                ),
            )
        brands = sorted(reference.brand.unique())
        brand_column, model_column = st.columns(2)
        with brand_column:
            brand = st.selectbox(
                "Марка",
                brands,
                index=brands.index("Maruti"),
                key="manual_brand",
            )
        models = sorted(
            reference.loc[reference.brand.eq(brand), "model"].unique()
        )
        with model_column:
            return st.selectbox(
                "Модель",
                models,
                index=models.index("Maruti Dzire") if brand == "Maruti" else 0,
                format_func=lambda model: short_model_name(model, brand),
                key=f"manual_model_{brand}",
            )


def vehicle_form(
    name: str,
) -> tuple[pd.DataFrame, tuple[float | None, int | None]] | None:
    """Return one submitted row and its independently nullable Nm and RPM."""
    with st.form("manual_form", border=True):
        st.subheader("Автомобиль и история")
        left, right = st.columns(2)
        with left:
            year = st.number_input(
                "Год выпуска", value=None, step=1, key="manual_year"
            )
            fuel = st.selectbox(
                "Топливо",
                ["Diesel", "Petrol", "CNG", "LPG"],
                format_func=CATEGORY_LABELS.get,
                key="manual_fuel",
            )
            owner = st.selectbox(
                "История владения",
                [
                    "First Owner",
                    "Second Owner",
                    "Third Owner",
                    "Fourth & Above Owner",
                    "Test Drive Car",
                ],
                format_func=CATEGORY_LABELS.get,
                key="manual_owner",
            )
        with right:
            odometer = st.number_input(
                "Пробег, км", value=None, step=1000, key="manual_km"
            )
            transmission = st.selectbox(
                "Коробка передач",
                ["Manual", "Automatic"],
                format_func=CATEGORY_LABELS.get,
                key="manual_transmission",
            )
            seller = st.selectbox(
                "Продавец",
                ["Individual", "Dealer", "Trustmark Dealer"],
                format_func=CATEGORY_LABELS.get,
                key="manual_seller",
            )
        st.subheader("Технические характеристики")
        left, right = st.columns(2)
        with left:
            engine = st.number_input(
                "Объём двигателя, см³", value=None, step=1, key="manual_engine"
            )
            mileage = st.number_input(
                "Эффективность, км/л (газ — км/кг)",
                value=None,
                step=0.1,
                key="manual_mileage",
                help=(
                    "Это расстояние на единицу топлива, не расход в л/100 км. "
                    "Как в ноутбуке, единицы не пересчитываются."
                ),
            )
        with right:
            power = st.number_input(
                "Мощность, bhp", value=None, step=1.0, key="manual_power"
            )
            seats = st.number_input(
                "Посадочные места", value=None, step=1, key="manual_seats"
            )
        with st.container(key="manual_torque_pair"):
            torque_column, rpm_column = st.columns(
                2, vertical_alignment="bottom"
            )
            with torque_column:
                torque = st.number_input(
                    "Крутящий момент, Nm",
                    min_value=0.0,
                    value=None,
                    step=0.1,
                    format="%.2f",
                    key="manual_torque_nm",
                )
            with rpm_column:
                rpm = st.number_input(
                    "Обороты, rpm",
                    min_value=0,
                    value=None,
                    step=1,
                    key="manual_torque_rpm",
                    help="Обороты при максимальном крутящем моменте.",
                )
            st.caption("Для каждого пустого поля используется своя медиана.")

        submitted = st.form_submit_button(
            "Рассчитать стоимость",
            type="primary",
            key="manual_submit",
            icon=":material/calculate:",
            width="stretch",
        )

    if not submitted:
        return None

    torque_text = None
    if torque is not None and rpm is not None:
        torque_text = f"{Decimal(str(torque)):f} Nm @ {rpm} rpm"
    row = pd.DataFrame(
        [
            dict(
                name=name,
                year=year,
                km_driven=odometer,
                fuel=fuel,
                seller_type=seller,
                transmission=transmission,
                owner=owner,
                mileage=mileage,
                engine=engine,
                max_power=power,
                torque=torque_text,
                seats=seats,
                torque_nm=torque,
                max_torque_rpm=rpm,
            )
        ]
    )
    return row, (torque, rpm)


def show_manual_result(
    submission: tuple[pd.DataFrame, tuple[float | None, int | None]] | None,
    model: Pipeline,
    imputer: SimpleImputer,
    reference: pd.DataFrame,
) -> None:
    """Score a submitted row and display the latest result and download.

    Args:
        submission: Submitted row with separate torque values, if any.
        model: Fitted price pipeline.
        imputer: Fitted median imputer.
        reference: Processed training data for range checks.
    """
    if submission is not None:
        raw, torque = submission
        try:
            st.session_state.manual_result = predict_rows(
                raw, model, imputer, reference, manual_torque=torque
            )
            st.session_state.manual_input = raw
        except InputError as exc:
            st.session_state.manual_result = None
            st.error(str(exc))

    if st.session_state.manual_result is not None:
        st.space("medium")
        st.header("Результат последнего расчёта")
        st.caption(
            "После изменения полей нажмите «Рассчитать стоимость» ещё раз."
        )
        show_result(st.session_state.manual_result)
        st.download_button(
            "Скачать расчёт CSV",
            csv_bytes(st.session_state.manual_result),
            "autovalue-car.csv",
            "text/csv",
            on_click="ignore",
        )
        with st.expander("Характеристики последнего расчёта"):
            table(
                st.session_state.manual_input.rename(
                    columns={
                        "torque_nm": "Крутящий момент, Nm",
                        "max_torque_rpm": "Обороты, rpm",
                    }
                ),
                alt="Исходные характеристики последнего расчёта",
            )


def show_estimate_context() -> None:
    """Explain the limits of one estimate and the defaults in the form."""
    st.header("Оценка с контекстом")
    st.subheader("Граница применимости")
    st.markdown(
        "Модель обучалась на автомобилях 1983–2020 годов. Новые модели и "
        "характеристики вне обучающего диапазона требуют осторожной "
        "интерпретации."
    )
    st.subheader("Если данных не хватает")
    st.markdown(
        "Числовые пропуски заполняются сохранёнными медианами. Марку, "
        "модель и "
        "категориальные поля нужно указать."
    )
    st.subheader("Без скрытой уверенности")
    st.markdown(
        "Приложение показывает один прогноз. Доверительный интервал не "
        "рассчитывался и не добавляется."
    )
    st.caption(
        "Начальные значения формы — реальный автомобиль из обучающей выборки."
    )


st.title("Оценка автомобиля")
st.markdown(
    "Введите характеристики и получите оценку сохранённой модели. Неизвестные "
    "числовые значения можно оставить пустыми."
)
model, imputer = artifacts()
form_column, explanation = st.columns([2.1, 1], gap="large")
with form_column:
    reference = clean_data("train")
    name = choose_vehicle(reference)
    show_manual_result(vehicle_form(name), model, imputer, reference)

with explanation:
    show_estimate_context()
