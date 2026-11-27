"""Explore the original and processed vehicle datasets."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from charts import COLORS, GOLD, show, wrap_labels
from ml import NUM_COLUMNS, car_name_columns, parse_raw, short_model_name
from ui import (
    CATEGORY_LABELS,
    LABELS,
    category_label,
    clean_data,
    feature_label,
    number,
    raw_data,
    table,
)

RAW_VIEW = "Исходные данные"
PROCESSED_VIEW = "Предобработанные данные"
NUMERIC_FILTERS = {
    "km_driven": ("Пробег, км", 0),
    "selling_price": ("Стоимость, ед.", 0),
    "engine": ("Объём двигателя, см³", 0),
    "max_power": ("Мощность, bhp", 2),
    "mileage": ("Топливная экономичность, км/л или км/кг", 2),
    "torque": ("Крутящий момент, Н·м", 2),
}
CATEGORY_FILTERS = {
    "seller_type": "Продавец",
    "owner": "История владения",
    "seats": "Посадочные места",
}
OWNER_ORDER = {
    "First Owner": 0,
    "Second Owner": 1,
    "Third Owner": 2,
    "Fourth & Above Owner": 3,
    "Test Drive Car": 4,
}


def reset_filters() -> None:
    """Start a fresh set of filter widgets with their initial values."""
    st.session_state.eda_filter_revision = (
        st.session_state.get("eda_filter_revision", 0) + 1
    )


def filter_key(column: str) -> str:
    """Identify a filter within the current set of selections."""
    revision = st.session_state.get("eda_filter_revision", 0)
    return f"eda_filter_{revision}_{column}"


@st.cache_data(show_spinner=False)
def raw_filter_data(split: str) -> pd.DataFrame:
    """Cache numeric filter values and name keys without filling raw gaps."""
    source = raw_data(split)
    return (
        parse_raw(source)
        .join(car_name_columns(source.name))
        .assign(selling_price=source.selling_price)
    )


def select_category(
    values: pd.Series, label: str, empty: str
) -> str | float | None:
    """Select an observed input category or leave it unrestricted."""
    observed = sorted(values.dropna().unique())
    if values.name == "owner":
        observed.sort(
            key=lambda owner: OWNER_ORDER.get(owner, len(OWNER_ORDER))
        )
    options = {
        value: category_label(value)
        if isinstance(value, str)
        else number(value)
        for value in observed
    }
    return st.selectbox(
        label,
        [None, *options],
        format_func=lambda value: options.get(value, empty),
        placeholder=empty,
        key=filter_key(values.name),
    )


def numeric_filter(values: pd.Series, label: str, digits: int) -> pd.Series:
    """Apply the entered inclusive bounds and keep gaps for an empty range."""
    observed = values.dropna()
    bounds = (
        ("min", "От", observed.min()),
        ("max", "До", observed.max()),
    )
    limits: list[int | float | None] = []
    with st.container(gap="xxsmall"):
        st.markdown(f"**{label}**")
        columns = st.columns(2, gap="xsmall", wrap=False)
        for column, (bound, side, edge) in zip(columns, bounds, strict=True):
            with column, st.container(gap="xxsmall"):
                st.caption(side)
                value = st.number_input(
                    f"{label} — {side}",
                    value=None,
                    step=0.01 if digits else 1,
                    format=f"%.{digits}f" if digits else "%d",
                    placeholder=number(edge, digits)
                    if not observed.empty
                    else None,
                    disabled=observed.empty,
                    label_visibility="collapsed",
                    key=filter_key(f"{values.name}_{bound}"),
                )
                limits.append(value)

        lower, upper = limits
        if lower is not None and upper is not None and lower > upper:
            st.caption("Укажите «До» не меньше «От».")

    mask = pd.Series(True, index=values.index)
    if lower is not None:
        mask &= values.ge(lower)
    if upper is not None:
        mask &= values.le(upper)
    return mask.fillna(False)


def filter_data(data: pd.DataFrame, start_year: int) -> pd.Series:
    """Return a row mask shared by the dataset, figures and summaries."""
    with st.container(border=True, key="eda_filters"):
        brand_column, model_column, fuel_column, transmission_column = (
            st.columns(4)
        )
        with brand_column:
            brand = st.selectbox(
                "Марка",
                [None, *sorted(data.brand.unique())],
                format_func=lambda value: value or "Все марки",
                key=filter_key("brand"),
            )
        with model_column:
            models = sorted(data.loc[data.brand.eq(brand), "model"].unique())
            model = st.selectbox(
                "Модель",
                [None, *models] if brand else [],
                format_func=lambda value: (
                    short_model_name(value, brand) if value else "Все модели"
                ),
                disabled=brand is None,
                placeholder="Сначала выберите марку",
                key=filter_key(f"model_{brand}"),
            )
        with fuel_column:
            fuel = select_category(data.fuel, "Топливо", "Все типы")
        with transmission_column:
            transmission = select_category(
                data.transmission, "Коробка передач", "Все типы"
            )

        years = st.slider(
            "Годы выпуска",
            start_year,
            2026,
            (start_year, 2026),
            key=filter_key("years"),
        )
        mask = pd.Series(True, index=data.index)
        if years != (start_year, 2026):
            mask &= data.year.between(*years)
        for column, value in [
            ("brand", brand),
            ("model", model),
            ("fuel", fuel),
            ("transmission", transmission),
        ]:
            if value is not None:
                mask &= data[column].eq(value).fillna(False)

        extra = st.expander("Дополнительные фильтры")
        with extra, st.container(key="eda_additional_filters"):
            st.caption(
                "В пустых полях видны границы текущей выборки. "
                "Укажите одну или обе границы, чтобы применить фильтр. "
                "При активном фильтре строки без значения исключаются."
            )
            with st.grid(3, min_column_width=230):
                for column, (label, digits) in NUMERIC_FILTERS.items():
                    mask &= numeric_filter(data[column], label, digits)
                for column, label in CATEGORY_FILTERS.items():
                    value = select_category(
                        data[column], label, "Любое значение"
                    )
                    if value is not None:
                        mask &= data[column].eq(value).fillna(False)
        st.button("Сбросить фильтры", key="eda_reset", on_click=reset_filters)
    return mask


def show_sample_summary(data: pd.DataFrame) -> None:
    """Display the filtered sample's median price and missing-cell count."""
    with st.container(horizontal=True, gap="medium"):
        st.metric(
            "Медианная цена, ед.",
            number(data.selling_price.median()),
            width=260,
        )
        st.metric(
            "Пропущенных ячеек", number(data.isna().sum().sum()), width=230
        )


def show_distributions(data: pd.DataFrame, numeric: pd.DataFrame) -> None:
    """Plot frequencies of a selected numerical or categorical feature."""
    left, right = st.columns([2.4, 1], gap="large")
    with left:
        column = st.selectbox(
            "Показатель",
            ["selling_price", *NUM_COLUMNS, "fuel", "transmission", "owner"],
            format_func=LABELS.__getitem__,
            key="eda_distribution",
        )
        if column in ["fuel", "transmission", "owner"]:
            counts = (
                data[column].map(category_label).value_counts().sort_values()
            )
            figure = go.Figure(
                go.Bar(
                    x=counts.values,
                    y=counts.index,
                    orientation="h",
                    marker_color=GOLD,
                    hovertemplate="%{y}<br>Автомобилей: %{x}<extra></extra>",
                )
            )
            figure.update_layout(
                xaxis_title="Автомобилей",
                yaxis_title=None,
                title_text="Частота категорий",
            )
        else:
            log = st.toggle(
                "Логарифмическая шкала частоты", key="eda_log_frequency"
            )
            figure = px.histogram(
                numeric,
                x=column,
                nbins=40,
                color_discrete_sequence=[GOLD],
                labels=LABELS,
                log_y=log,
            )
            figure.update_layout(
                yaxis_title="Автомобилей",
                bargap=0.08,
                title_text="Частота значений",
            )
            figure.update_traces(
                hovertemplate=(
                    "Значение: %{x}<br>Автомобилей: %{y}<extra></extra>"
                ),
            )
        show(
            figure,
            f"Распределение: {LABELS[column]}",
            "eda_distribution_chart",
        )
    with right:
        st.space("large")
        st.header("У выборки есть контекст")
        st.markdown(
            f"Средняя цена **{number(data.selling_price.mean())}**, "
            f"медианная — **{number(data.selling_price.median())}** ед."
        )
        st.markdown(
            "Разница между средней и медианой показывает влияние дорогих "
            "автомобилей. Выбросы остаются на графике."
        )
        st.caption(
            "Наведите курсор для деталей. Масштаб графика можно менять.  \n"
            "Двойной щелчок возвращает исходный вид."
        )


def show_relationships(data: pd.DataFrame, numeric: pd.DataFrame) -> None:
    """Plot a pair of numerical features colored by fuel category."""
    x_column, y_column, scale_column = st.columns(
        [1, 1, 1], vertical_alignment="bottom"
    )
    with x_column:
        x = st.selectbox(
            "По горизонтали",
            NUM_COLUMNS,
            index=4,
            format_func=LABELS.__getitem__,
            key="eda_x",
        )
    with y_column:
        y = st.selectbox(
            "По вертикали",
            ["selling_price", *NUM_COLUMNS],
            format_func=LABELS.__getitem__,
            key="eda_y",
        )
    with scale_column:
        log = st.toggle(
            "Логарифмическая вертикальная шкала", key="eda_log_price"
        )
    plot_data = numeric.copy()
    plot_data["Топливо"] = data.fuel.map(CATEGORY_LABELS)
    usable = plot_data[[x, y]].notna().all(axis=1)
    if log:
        usable &= plot_data[y] > 0
    figure = px.scatter(
        plot_data.loc[usable],
        x=x,
        y=y,
        color="Топливо",
        opacity=0.6,
        labels=LABELS,
        color_discrete_sequence=COLORS,
        log_y=log,
    )
    figure.update_traces(marker_size=6)
    figure.update_layout(title_text="Связь признаков", margin_b=105)
    show(figure, f"Связь {LABELS[x]} и {LABELS[y]}", "eda_scatter", height=500)
    st.caption(
        f"На графике {number(usable.sum())} строк: пропуски в выбранных осях "
        "не рисуются; для логарифмической шкалы нужны положительные значения."
    )


def show_correlations(numeric: pd.DataFrame) -> None:
    """Display pairwise correlations for the selected method and features."""
    method = st.segmented_control(
        "Метод",
        ["Пирсон", "Спирмен"],
        default="Пирсон",
        required=True,
        key="eda_corr_method",
    )
    columns = st.multiselect(
        "Числовые признаки",
        ["selling_price", *NUM_COLUMNS],
        default=["selling_price", "year", "km_driven", "engine", "max_power"],
        format_func=LABELS.__getitem__,
        key="eda_corr_columns",
    )
    if len(columns) < 2:
        st.info("Выберите хотя бы два признака для матрицы корреляций.")
    else:
        correlations = numeric[columns].corr(
            method="pearson" if method == "Пирсон" else "spearman"
        )
        short_labels = {
            "selling_price": "Цена",
            "year": "Год",
            "km_driven": "Пробег",
            "mileage": "Км/л",
            "engine": "Объём",
            "max_power": "Мощность",
            "torque": "Момент",
            "seats": "Места",
            "max_torque_rpm": "Обороты",
        }
        figure = go.Figure(
            go.Heatmap(
                z=correlations.to_numpy(),
                x=[short_labels[column] for column in columns],
                y=[short_labels[column] for column in columns],
                zmin=-1,
                zmax=1,
                colorscale=[[0, "#587686"], [0.5, "#F4F3EE"], [1, "#B0823A"]],
                text=[
                    [
                        f"{value:.2f}" if pd.notna(value) else ""
                        for value in row
                    ]
                    for row in correlations.to_numpy()
                ],
                texttemplate="%{text}",
                textfont=dict(
                    size=19
                    if len(columns) <= 3
                    else 16
                    if len(columns) <= 6
                    else 13
                ),
                hoverongaps=False,
                xgap=1,
                ygap=1,
                showscale=True,
                colorbar=dict(thickness=9, len=0.82, tickvals=[-1, 0, 1]),
                hovertemplate=(
                    "%{x} / %{y}<br>Корреляция: %{z:.3f}<extra></extra>"
                ),
            )
        )
        count = len(columns)
        figure.update_layout(title_text=f"Корреляции: {method}")
        figure.update_xaxes(
            tickangle=-50 if count > 3 else 0,
            constrain="domain",
            showgrid=False,
        )
        figure.update_yaxes(
            autorange="reversed",
            scaleanchor="x",
            scaleratio=1,
            constrain="domain",
            showgrid=False,
        )
        width = min(680, 215 + count * 68)
        density = "dense" if count > 6 else "medium" if count > 3 else "small"
        with st.container(
            key=f"correlations_{density}",
            width=width,
            height=width - 15,
            border=False,
        ):
            show(
                figure,
                f"Матрица корреляций: {method}",
                "eda_correlation",
                height=width - 15,
                stretch_height=True,
            )
        st.caption(
            "Корреляции рассчитаны по доступным парам наблюдений. Пустые "
            "значения означают недостаток данных или постоянный признак. "
            "Отбор автомобилей меняет результат."
        )
        st.caption(
            "Наведите курсор или коснитесь ячейки, чтобы увидеть значение."
        )


def show_data_quality(data: pd.DataFrame) -> None:
    """Report missing values, duplicates and handling of incomplete fields."""
    missing_column, duplicates_column = st.columns(2, gap="large")
    with missing_column:
        st.header("Пропуски по признакам")
        missing = data.isna().sum().sort_values()
        missing = missing[missing > 0]
        if missing.empty:
            st.success("В выбранных данных нет пустых ячеек.")
        else:
            labels = [LABELS.get(column, column) for column in missing.index]
            figure = go.Figure(
                go.Bar(
                    x=missing.values,
                    y=labels,
                    orientation="h",
                    marker_color=GOLD,
                )
            )
            figure.update_yaxes(
                tickmode="array", tickvals=labels, ticktext=wrap_labels(labels)
            )
            figure.update_layout(
                xaxis_title="Пустых ячеек", title_text="Пропуски"
            )
            show(
                figure,
                "Количество пропущенных значений по столбцам",
                "eda_missing",
            )
    with duplicates_column:
        st.header("Повторы и преобразования")
        st.metric("Полных дубликатов", number(data.duplicated().sum()))
        feature_columns = [c for c in data.columns if c != "selling_price"]
        st.metric(
            "Повторов характеристик",
            number(data.duplicated(subset=feature_columns).sum()),
        )
        st.markdown(
            "При обучении сохранялась первая строка с одинаковыми "
            "характеристиками, даже если цены различались. **Пользовательский "
            "CSV не проходит удаление дубликатов.**"
        )
        st.caption(
            "В исходном max_power встречается строка « bhp»: это неполное "
            "значение, которое после разбора становится пропуском. Раздел с "
            "пропусками выше считает именно исходные пустые ячейки."
        )


def show_statistics(data: pd.DataFrame, numeric: pd.DataFrame) -> None:
    """Display sample rows and numerical and categorical summaries."""
    st.header("Данные выбранного среза")
    display = data
    if "model" in data:
        display = data.assign(
            model=[
                short_model_name(model, brand)
                for brand, model in zip(data.brand, data.model, strict=True)
            ]
        )
    table(display, height=350, alt="Строки выбранной выборки после фильтров")
    st.header("Числовая статистика")
    stats = (
        numeric.select_dtypes(include="number")
        .describe()
        .T.reset_index(names="Признак")
    )
    stats["Признак"] = stats["Признак"].map(feature_label)
    table(stats, alt="Описательная статистика числовых признаков")
    st.header("Категориальная статистика")
    categories = data.select_dtypes(include=["object", "string"])
    if len(categories.columns):
        table(
            categories.describe().T.reset_index(names="Признак"),
            alt="Частоты и число уникальных категорий",
        )


st.title("Исследование данных")
st.markdown(
    "Найдите закономерности за ценой. Сравните выборки и посмотрите, как "
    "предобработка меняет данные."
)
with st.container(horizontal=True, gap="medium"):
    split_label = st.segmented_control(
        "Выборка",
        ["Обучающая выборка", "Тестовая выборка"],
        default="Обучающая выборка",
        key="eda_split",
        required=True,
        wrap=True,
        on_change=reset_filters,
    )
    view = st.segmented_control(
        "Обработка данных",
        [RAW_VIEW, PROCESSED_VIEW],
        default=RAW_VIEW,
        key="eda_view",
        required=True,
        wrap=True,
        on_change=reset_filters,
    )
split = "train" if split_label == "Обучающая выборка" else "test"
original = raw_data(split)
if view == RAW_VIEW:
    source = original
    filter_values = raw_filter_data(split)
    st.caption("Исходные строки и пропуски сохранены")
else:
    source = filter_values = clean_data(split)
    st.caption(
        "Пропуски заполнены медианными значениями обучающей выборки. "
        "Добавлены марка, модель и новые признаки. Из обучающей выборки "
        "удалено 1 159 дубликатов по признакам. Из тестовой выборки "
        "дубликаты не удалялись."
    )

mask = filter_data(filter_values, int(original.year.min()))
data = source.loc[mask]
st.caption(
    f"Показано {number(len(data))} из {number(len(source))} автомобилей"
)
if data.empty:
    st.info(
        "Измените условия поиска или нажмите «Сбросить фильтры».",
        title="Автомобили не найдены",
    )
    st.stop()

numeric = filter_values.loc[mask]
if view == RAW_VIEW:
    numeric = numeric.drop(columns=["brand", "model"])
show_sample_summary(data)

mode = st.segmented_control(
    "Что исследуем",
    [
        "Распределения",
        "Связи",
        "Корреляции",
        "Качество данных",
        "Таблица и статистика",
    ],
    default="Распределения",
    required=True,
    wrap=True,
    label_visibility="collapsed",
    key="eda_mode",
)

if mode == "Распределения":
    show_distributions(data, numeric)
elif mode == "Связи":
    show_relationships(data, numeric)
elif mode == "Корреляции":
    show_correlations(numeric)
elif mode == "Качество данных":
    show_data_quality(data)
else:
    show_statistics(data, numeric)
