"""Explain the trained Ridge model and its test results."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from charts import BLUE, GOLD, show, wrap_labels
from ml import csv_bytes
from ui import artifacts, feature_label, number, saved_metrics, table


def show_test_metrics(metrics: pd.DataFrame) -> None:
    """Display the final model's evaluated test metrics."""
    final = metrics.iloc[-1]
    with st.container(horizontal=True, gap="medium"):
        st.metric(
            "R² на тестовой выборке", number(final.r2_test, 4), width=250
        )
        st.metric(
            "RMSE, ед. датасета",
            number(final.rmse_test),
            width=240,
            help="Корень из MSE. Большие ошибки сильнее влияют на RMSE.",
        )
        st.metric(
            "В пределах ±10% от цены",
            f"{number(final.within_10_percent_test * 100, 1)}%",
            width=270,
        )


def show_metric_tables(metrics: pd.DataFrame) -> None:
    """Show regression scores and both metrics for business decisions."""
    quality = {"r2": "R²", "mse": "MSE", "rmse": "RMSE"}
    business = {
        "within_10_percent": "±10%",
        "custom_minus5_plus15": "−5%…+15%",
    }
    with st.expander("Все сохранённые метрики"):
        for split, label in [
            ("train", "Обучающая выборка"),
            ("test", "Тестовая выборка"),
        ]:
            st.subheader(label)
            columns = {f"{key}_{split}": name for key, name in quality.items()}
            values = metrics[["model", *columns]].copy()
            for metric, digits in [("r2", 4), ("mse", 4), ("rmse", 2)]:
                column = f"{metric}_{split}"
                values[column] = values[column].map(
                    lambda value: number(value, digits)
                )
            table(
                values.rename(columns={"model": "Модель", **columns}),
                alt=f"R², MSE и RMSE. {label}",
            )
            columns = {
                f"{key}_{split}": name for key, name in business.items()
            }
            values = metrics[["model", *columns]].copy()
            for column in columns:
                values[column] = values[column].map(
                    lambda value: f"{number(value * 100, 1)}%"
                )
            table(
                values.rename(columns={"model": "Модель", **columns}),
                alt=f"Бизнес-метрики. {label}",
            )
        alpha = metrics.dropna(subset="alpha")[["model", "alpha"]].copy()
        alpha["alpha"] = alpha["alpha"].map(str)
        table(
            alpha.rename(columns={"model": "Модель", "alpha": "Alpha"}),
            alt="Подобранные значения alpha для гребневых регрессий",
        )
        st.caption(
            "В таблицах бизнес-метрик семь моделей. Эксперимент с L0 "
            "приведён отдельно в ноутбуке."
        )


def show_comparison(metrics: pd.DataFrame) -> None:
    """Compare saved test scores in the notebook's experiment order."""
    st.header("Что дало прирост")
    labels = metrics.model
    figure = go.Figure(
        go.Bar(
            x=metrics.r2_test,
            y=labels,
            orientation="h",
            marker_color=[BLUE] * 5 + ["#9EAD9A", GOLD],
            text=metrics.r2_test,
            texttemplate="%{text:.4f}",
            textposition="outside",
            cliponaxis=False,
            customdata=labels,
            hovertemplate=(
                "%{customdata}<br>R<sup>2</sup> на тестовой выборке: "
                "%{x:.4f}<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        title_text="Сравнение моделей",
        xaxis=dict(
            title="R<sup>2</sup> на тестовой выборке",
            range=[0, 1.3],
            tickvals=[0, 0.5, 1],
        ),
        yaxis=dict(
            autorange="reversed",
            tickmode="array",
            tickvals=labels,
            ticktext=wrap_labels(labels, width=22),
        ),
    )
    show(
        figure,
        "Сравнение семи моделей по R² на тестовой выборке",
        "model_comparison",
        710,
    )
    ridge, final = metrics.iloc[-2], metrics.iloc[-1]
    category_column, metric_column = st.columns(2, gap="large")
    with category_column:
        st.header("Категории меняют результат")
        st.markdown(
            "Добавление марки, модели и других категорий повысило R² с "
            f"**{number(metrics.iloc[0].r2_test, 4)} "
            f"до {number(ridge.r2_test, 4)}**. "
            "Четыре новых признака довели его до "
            f"**{number(final.r2_test, 4)}**."
        )
    with metric_column:
        st.header("Метрика зависит от задачи")
        within_ten = number(final.within_10_percent_test * 100, 1)
        asymmetric = number(ridge.custom_minus5_plus15_test * 100, 1)
        st.markdown(
            "На тестовой выборке Ridge + Feature Engineering лидирует "
            f"по симметричной метрике с **{within_ten}%** прогнозов "
            "в пределах ±10%. По асимметричной метрике лучшей стала Ridge "
            f"без дополнительных признаков с **{asymmetric}%** прогнозов "
            "в пределах −5%…+15%. Финальная модель выбрана "
            "по R² и симметричной бизнес-метрике."
        )
        st.caption(
            "Асимметричная метрика использует (прогноз - цена) / цену. "
            "Допустимая ошибка составляет от -5% до +15% включительно. "
            "К занижению цены требования строже."
        )
    show_metric_tables(metrics)


def show_coefficients(model: Pipeline) -> None:
    """Plot a group of Ridge coefficients and offer the full export."""
    preprocessor = model.named_steps["preprocessor"]
    estimator = model.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()
    weights = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": estimator.coef_,
        }
    )
    numeric_names = list(preprocessor.transformers_[0][2])
    group = st.segmented_control(
        "Группа признаков",
        ["Числовые", "Категории"],
        default="Числовые",
        required=True,
        key="model_coefficient_group",
    )
    if group == "Числовые":
        selected = weights[weights.feature.isin(numeric_names)].copy()
        st.caption(
            "Числовые признаки стандартизированы. Коэффициент показывает "
            "изменение прогноза при изменении признака на одно обучающее "
            "стандартное отклонение, при остальных равных."
        )
    else:
        count = st.slider(
            "Количество положительных и отрицательных коэффициентов",
            3,
            15,
            6,
            key="model_coefficient_count",
            help="Количество отображаемых коэффициентов каждого знака",
        )
        categories = weights[~weights.feature.isin(numeric_names)]
        selected = pd.concat(
            [
                categories[categories.coefficient > 0].nlargest(
                    count, "coefficient"
                ),
                categories[categories.coefficient < 0].nsmallest(
                    count, "coefficient"
                ),
            ]
        )
    selected = selected.sort_values("coefficient")
    labels = selected.feature.map(feature_label)
    tick_labels = wrap_labels(labels)
    figure = go.Figure(
        go.Bar(
            x=selected.coefficient,
            y=selected.feature,
            orientation="h",
            marker_color=np.where(selected.coefficient >= 0, GOLD, BLUE),
            customdata=np.column_stack([labels, selected.feature]),
            hovertemplate=(
                "%{customdata[0]}<br>%{customdata[1]}<br>Коэффициент: "
                "%{x:,.2f}<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        title_text="Коэффициенты Ridge", xaxis_title="Коэффициент, ед. цены"
    )
    figure.update_yaxes(
        tickmode="array", tickvals=selected.feature, ticktext=tick_labels
    )
    figure.update_xaxes(nticks=5)
    figure.add_vline(x=0, line_color="#121820", line_width=1)
    show(
        figure,
        "Положительные коэффициенты выделены золотом, отрицательные — синим",
        "model_coefficients",
        max(460, len(selected) * 55 + 110),
    )
    st.markdown(
        "**Золотым цветом обозначены положительные коэффициенты, "
        "синим — отрицательные.** Это связи внутри модели, "
        "а не доказательство причинности."
    )
    with st.expander("Полные имена, базовые категории и свободный член"):
        table(
            weights.assign(label=weights.feature.map(feature_label)),
            alt="Все коэффициенты с исходными именами признаков",
        )
        encoder = preprocessor.named_transformers_["cat"]
        bases = pd.DataFrame(
            {
                "Признак": preprocessor.transformers_[1][2],
                "Базовая категория": [
                    str(categories[int(index)])
                    for categories, index in zip(
                        encoder.categories_, encoder.drop_idx_
                    )
                ],
            }
        )
        table(bases, alt="Базовые категории OneHotEncoder")
        st.caption(
            f"Свободный член: {number(estimator.intercept_, 4)}. "
            f"Alpha: {estimator.alpha:.10f}."
        )
    st.download_button(
        "Скачать все коэффициенты",
        csv_bytes(weights),
        "autovalue-coefficients.csv",
        "text/csv",
        on_click="ignore",
    )


def show_pipeline(model: Pipeline, imputer: SimpleImputer) -> None:
    """Explain the fitted preprocessing steps and model limitations."""
    st.header("Путь от объявления до прогноза")
    preprocessor = model.named_steps["preprocessor"]
    st.caption(
        f"{model.n_features_in_} входных признаков · "
        f"{len(preprocessor.get_feature_names_out())} коэффициентов"
    )
    st.markdown(
        "1. **Разбор чисел.** Из mileage, engine и max_power извлекается "
        "первое число. Для torque приоритет имеет единица сразу после "
        "значения момента. Кгс·м переводятся в Н·м с коэффициентом 9,80665. "
        "Для диапазона оборотов берётся верхняя граница, для допуска "
        "`+/-` — центральное значение. Неуказанные обороты, обороты выше "
        "10 000 и момент от 100 кгс·м считаются пропусками.\n"
        "2. **Заполнение пропусков.** Используются сохранённые медианы "
        "обучающей выборки. Объём и число мест приводятся к целым.\n"
        "3. **Марка, модель и новые признаки.** Парсер учитывает составные "
        "марки и исключения. Например, BMW 3 Series образует марку BMW "
        "и категорию модели BMW 3 Series. Добавляются мощность на литр, "
        "момент на литр, квадрат (год − 2000) и индикатор третьего владельца "
        "или далее.\n"
        "4. **Обученные преобразования.** StandardScaler для чисел, "
        "OneHotEncoder для категорий и прогноз Ridge."
    )
    medians = pd.DataFrame(
        {
            "Признак": imputer.feature_names_in_,
            "Медиана обучения": imputer.statistics_,
        }
    )
    with st.expander("Сохранённые медианы"):
        table(medians, alt="Медианы, сохранённые в imputer.pkl")
    st.header("Границы модели")
    st.markdown(
        "- Данные заканчиваются автомобилями 2020 года. Валюта в учебных CSV "
        "не указана.\n"
        "- Парсер использует правила для известных составных моделей. "
        "За пределами этих правил берётся первое слово после марки.\n"
        "- Неизвестные категории получают нулевые индикаторы. Это снижает "
        "надёжность оценки.\n"
        "- Км/л и км/кг используются как одно числовое поле без пересчёта.\n"
        "- Линейная модель может выдавать отрицательную цену. Такие значения "
        "отмечаются и сохраняются в результатах."
    )


st.title("Модель без чёрного ящика")
st.markdown(
    "Линейная модель регрессии с L2-регуляризацией (гребневая регрессия)."
)
model, imputer = artifacts()
metrics = pd.DataFrame(saved_metrics()["models"])
show_test_metrics(metrics)

mode = st.segmented_control(
    "О модели",
    ["Качество", "Коэффициенты", "Как работает"],
    default="Качество",
    required=True,
    key="model_mode",
)

if mode == "Качество":
    show_comparison(metrics)
elif mode == "Коэффициенты":
    show_coefficients(model)
else:
    show_pipeline(model, imputer)
