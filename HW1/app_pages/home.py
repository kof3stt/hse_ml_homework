"""Render the AutoValue overview and its entry points."""

import streamlit as st

from ui import number, raw_data, saved_metrics


def show_intro() -> None:
    """Display the overview title, introduction and primary actions."""
    title_column, actions_column = st.columns(
        [1.2, 1], gap="large", vertical_alignment="center"
    )
    with title_column:
        st.title("Что стоит за ценой автомобиля")

    with actions_column:
        st.markdown(
            "**AutoValue** помогает исследовать автомобильный рынок, "
            "оценивать стоимость автомобилей по их характеристикам и "
            "определять, какие факторы влияют на прогноз."
        )
        with st.container(horizontal=True):
            if st.button(
                "Оценить автомобиль",
                type="primary",
                key="home_estimate",
                icon=":material/directions_car:",
            ):
                st.switch_page("app_pages/estimate.py")
            if st.button("Исследовать данные", key="home_explore"):
                st.switch_page("app_pages/explore.py")


def show_metrics() -> None:
    """Display the dataset size and the final model's saved test metrics."""
    metrics = saved_metrics()["models"][-1]
    listing_count = len(raw_data("train")) + len(raw_data("test"))

    with st.container(horizontal=True, gap="medium"):
        st.metric(
            "Объявлений в исходных данных", number(listing_count), width=300
        )
        st.metric(
            "R² на тестовой выборке",
            number(metrics["r2_test"], 4),
            width=250,
            help=(
                "Коэффициент детерминации показывает, какую долю вариации "
                "стоимости автомобилей объясняет модель."
            ),
        )
        st.metric(
            "Прогнозов с ошибкой до 10%",
            f"{number(metrics['within_10_percent_test'] * 100, 1)}%",
            width=290,
            help=(
                "Доля автомобилей тестовой выборки, для которых "
                "относительная ошибка по абсолютной величине не превышает 10%."
            ),
        )


def show_model_context() -> None:
    """Explain which characteristics and metrics inform the estimate."""
    inputs_column, accuracy_column = st.columns([1.3, 1], gap="large")
    with inputs_column:
        st.header("От характеристики к оценке")
        st.markdown(
            "Год выпуска, пробег и мощность — только часть картины. Модель "
            "учитывает также марку, модель, тип продавца и историю владения."
        )
        st.markdown(
            "Исследуйте исходные данные, задайте параметры одного автомобиля "
            "или оцените весь список из CSV."
        )

    with accuracy_column:
        st.header("Точность отдельной оценки")
        test_count = len(raw_data("test"))
        score = saved_metrics()["models"][-1]["within_10_percent_test"]
        hits = round(test_count * score)
        st.markdown(
            f"**{number(hits)} из {number(test_count)}** прогнозов попали "
            "в пределы ±10% от цены. При оценке учитывайте ограничения "
            "модели и предупреждения."
        )
        if st.button("Как устроена модель", icon=":material/tune:"):
            st.switch_page("app_pages/model.py")


with st.container(key="home_intro"):
    show_intro()
with st.container(key="hero_image"):
    st.image(
        "/app/static/autovalue-hero.webp",
        width="stretch",
        alt="Медно-бронзовый Bugatti Chiron Pur Sport в тёмной студии",
    )
st.caption("Автомобиль на изображении не является объектом оценки")

show_metrics()
st.space("medium")
show_model_context()
