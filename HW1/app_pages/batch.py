"""Process uploaded CSVs and present row-level prediction results."""

import hashlib

import pandas as pd
import streamlit as st
from streamlit.typing import UploadedFile

from ml import RAW_COLUMNS, InputError, csv_bytes, predict_rows, read_user_csv
from ui import artifacts, clean_data, number, raw_data, table


def show_template() -> None:
    """Offer an example built from the original test rows."""
    st.header("Начните с примера")
    st.markdown(
        "В шаблоне — пять реальных автомобилей из тестовой выборки. "
        "Замените их "
        "своими данными, сохранив заголовки."
    )
    test = raw_data("test")
    examples = pd.concat(
        [
            test.head(3),
            test[test.name.str.startswith("Maruti Swift Dzire ")].head(1),
            test[test.name.str.startswith("Ford Fiesta Classic ")].head(1),
        ]
    )
    st.download_button(
        "Скачать пример CSV",
        csv_bytes(examples[RAW_COLUMNS]),
        "autovalue-example.csv",
        "text/csv",
        icon=":material/download:",
        key="batch_example",
        on_click="ignore",
    )


def show_csv_rules() -> None:
    """Explain the upload schema, supported units and row statuses."""
    with st.expander("Столбцы и правила заполнения"):
        st.code(",".join(RAW_COLUMNS), language=None, wrap_lines=True)
        st.markdown(
            "`selling_price` не требуется. Дополнительные столбцы "
            "сохраняются. "
            "Числа используют десятичную точку; `mileage`, `engine`, "
            "`max_power` допускают исходные единицы (`kmpl`, `km/kg`, `CC`, "
            "`bhp`)."
        )
        st.markdown(
            "В `torque` можно указать только момент (`400Nm`), момент с "
            "оборотами (`190 Nm @ 2000 rpm`), диапазон "
            "(`22.4 kgm at 1750-2750 rpm`) или допуск "
            "(`51Nm@ 4000+/-500rpm`). Допускается запись с двумя единицами "
            "(`380Nm(38.7kgm)@ 2500rpm`). Поле можно оставить пустым. "
            "Момент от 100 кгс·м и обороты выше 10 000 считаются пропусками. "
            "Числовые пропуски заполняются медианами. Категории записываются "
            "как в примере, с учётом регистра."
        )
        st.caption(
            "Пустая или некорректная запись получает статус «Ошибка». "
            "Незнакомые категории кодируются нулями и получают "
            "предупреждение. "
            "Дубликаты не удаляются."
        )


def show_batch_result(result: pd.DataFrame) -> None:
    """Display counts, a CSV download and the row-level results."""
    st.header("Результаты оценки")
    counts = result.autovalue_status.value_counts()
    with st.container(horizontal=True, gap="medium"):
        st.metric("Готово", number(counts.get("Готово", 0)), width=180)
        st.metric(
            "С предупреждениями", number(counts.get("Проверить", 0)), width=250
        )
        st.metric(
            "Требуют исправления", number(counts.get("Ошибка", 0)), width=250
        )
    st.download_button(
        "Скачать результаты CSV",
        csv_bytes(result),
        "autovalue-results.csv",
        "text/csv",
        type="primary",
        key="batch_download",
        icon=":material/download:",
        on_click="ignore",
    )
    display = result[
        [
            "autovalue_row",
            "name",
            "autovalue_prediction",
            "autovalue_status",
            "autovalue_message",
        ]
    ].rename(
        columns={
            "autovalue_row": "Строка",
            "name": "Автомобиль",
            "autovalue_prediction": "Прогноз, ед.",
            "autovalue_status": "Статус",
            "autovalue_message": "Пояснение",
        }
    )
    table(display, height=360, alt="Прогнозы и статусы каждой строки CSV")
    st.caption(
        f"Сохранены все {number(len(result))} строк и исходные столбцы. "
        "Числа в CSV не округлены; ошибочные строки содержат пустой прогноз."
    )


def review_upload(uploaded: UploadedFile, separator: str) -> None:
    """Preview a file and keep results tied to its content and delimiter.

    Args:
        uploaded: File selected in the uploader.
        separator: Delimiter option selected in the interface.
    """
    content = uploaded.getvalue()
    fingerprint = hashlib.sha256(content + separator.encode()).hexdigest()
    if fingerprint != st.session_state.batch_fingerprint:
        st.session_state.batch_result = None
        st.session_state.batch_fingerprint = fingerprint
    try:
        raw = read_user_csv(content, separator)
    except InputError as exc:
        st.error(str(exc), title="Файл требует исправления")
        st.stop()
    st.header(f"В файле {number(len(raw))} строк")
    table(raw.head(30), height=240, alt="Первые 30 строк загруженного CSV")
    st.caption(
        "Предпросмотр ограничен 30 строками. Расчёт и выгрузка включают весь "
        "файл."
    )
    if st.button(
        "Рассчитать весь файл",
        type="primary",
        key="batch_predict",
        icon=":material/calculate:",
    ):
        model, imputer = artifacts()
        with st.spinner("Рассчитываем стоимость и проверяем строки…"):
            st.session_state.batch_result = predict_rows(
                raw, model, imputer, clean_data("train")
            )

    result = st.session_state.batch_result
    if result is not None:
        show_batch_result(result)


st.title("Пакетная оценка")
st.markdown(
    "Один CSV — весь список автомобилей. Каждая исходная строка останется в "
    "результате вместе с прогнозом или пояснением ошибки."
)
left, right = st.columns([2, 1], gap="large")
with left:
    uploaded = st.file_uploader(
        "Загрузите CSV с характеристиками",
        type=["csv"],
        max_upload_size=10,
        key="batch_upload",
        help=(
            "UTF-8, до 10 МБ и 20 000 строк. Разделитель — запятая или "
            "точка с "
            "запятой."
        ),
    )
    separator = st.segmented_control(
        "Разделитель",
        ["Авто", "Запятая", "Точка с запятой"],
        default="Авто",
        required=True,
        key="batch_separator",
        wrap=True,
    )
with right:
    show_template()

show_csv_rules()

if uploaded is None:
    st.session_state.batch_result = None
    st.session_state.batch_fingerprint = None
    st.info(
        "Загрузите файл или скачайте пример, чтобы попробовать пакетную "
        "оценку.",
        icon=":material/upload_file:",
    )
else:
    review_upload(uploaded, separator)
