"""Run AutoValue from the repository root with Streamlit."""

import logging

import streamlit as st

from ml import BASE, ArtifactError

st.set_page_config(
    page_title="AutoValue | Аналитика автомобилей",
    page_icon=":material/directions_car:",
    layout="wide",
)
st.logo(str(BASE / "assets/wordmark.svg"), size="large")
st.html(BASE / "assets/styles.css")

for key in (
    "manual_result",
    "manual_input",
    "batch_result",
    "batch_fingerprint",
):
    st.session_state.setdefault(key, None)

manual_defaults = {
    "manual_year": 2014,
    "manual_km": 145500,
    "manual_engine": 1248,
    "manual_mileage": 23.4,
    "manual_power": 74.0,
    "manual_seats": 5,
    "manual_torque_nm": 190.0,
    "manual_torque_rpm": 2000,
}
for key, value in manual_defaults.items():
    st.session_state.setdefault(key, value)

pages = [
    st.Page(
        "app_pages/home.py",
        title="Обзор",
        icon=":material/home:",
        default=True,
        help="Возможности AutoValue и проверенные результаты модели.",
    ),
    st.Page(
        "app_pages/explore.py",
        title="Исследование",
        icon=":material/query_stats:",
        url_path="explore",
        help="Сравните распределения, связи и качество данных двух выборок.",
    ),
    st.Page(
        "app_pages/estimate.py",
        title="Оценка автомобиля",
        icon=":material/directions_car:",
        url_path="estimate",
        help="Введите характеристики одного автомобиля и получите прогноз.",
    ),
    st.Page(
        "app_pages/batch.py",
        title="Пакетная оценка",
        icon=":material/upload_file:",
        url_path="batch",
        help="Загрузите CSV, проверьте каждую строку и скачайте результаты.",
    ),
    st.Page(
        "app_pages/model.py",
        title="Модель",
        icon=":material/tune:",
        url_path="model",
        help="Сравнение экспериментов, коэффициенты и ограничения модели.",
    ),
]

page = st.navigation(pages, position="top")
try:
    page.run()
except (ArtifactError, OSError) as exc:
    logging.getLogger(__name__).exception(
        "Required local resource unavailable"
    )
    st.error(
        "Не удалось открыть данные или модель. Проверьте наличие файлов в HW1 "
        "и запуск из корневого uv-проекта.",
        title="Ресурс недоступен",
    )
    with st.expander("Подробности ошибки"):
        st.code(str(exc), language=None)

st.space("large")
st.caption("AutoValue / Учебное исследование цен автомобилей")
