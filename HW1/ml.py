"""Inference only. Training artifacts and notebook are never modified."""

from __future__ import annotations

import csv
import io
import pickle
import re
import warnings
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

BASE = Path(__file__).resolve().parent
RAW_COLUMNS = [
    "name",
    "year",
    "km_driven",
    "fuel",
    "seller_type",
    "transmission",
    "owner",
    "mileage",
    "engine",
    "max_power",
    "torque",
    "seats",
]
NUM_COLUMNS = [
    "year",
    "km_driven",
    "mileage",
    "engine",
    "max_power",
    "torque",
    "seats",
    "max_torque_rpm",
]
CAT_COLUMNS = [
    "fuel",
    "seller_type",
    "transmission",
    "owner",
    "brand",
    "model",
    "seats",
]
MODEL_COLUMNS = [
    "year",
    "km_driven",
    "fuel",
    "seller_type",
    "transmission",
    "owner",
    "mileage",
    "engine",
    "max_power",
    "torque",
    "seats",
    "max_torque_rpm",
    "brand",
    "model",
    "power_per_liter",
    "torque_per_liter",
    "year_squared",
    "third_owner_or_more",
]
RESULT_COLUMNS = [
    "autovalue_row",
    "autovalue_prediction",
    "autovalue_status",
    "autovalue_message",
]
NUM_PATTERN = r"(\d+(?:\.\d*)?)"
NUMBER = r"\d+(?:\.\d+)?"
KGM_PATTERN = r"kgm|kg-m|kg\.m"

KGM_TO_NM = 9.80665

TORQUE_PATTERN = re.compile(
    rf"^({NUMBER})\s*(nm|{KGM_PATTERN})?"
    rf"\s*(?:\([^)]*\))?"
    rf"\s*(?:(?:@|\bat\b|/)\s*({NUMBER})"
    rf"(?:\s*(?:-|~)\s*({NUMBER})|\s*\+/-\s*{NUMBER})?"
    rf"\s*(?:rpm)?"
    rf"\s*(?:\((nm|{KGM_PATTERN})\s*@\s*rpm\))?)?\s*$"
)

MAX_ROWS = 20_000
COMPOUND_BRANDS = ("Land Rover", "Ashok Leyland")

MODEL_EXCEPTIONS = {
    "Land Rover": {
        "Discovery Sport": "Discovery Sport",
        "Freelander 2": "Freelander 2",
        "Range Rover Evoque": "Range Rover Evoque",
    },
    "Ashok Leyland": {
        "Stile": "Stile",
    },
    "BMW": {
        "3 Series": "3 Series",
        "5 Series": "5 Series",
        "6 Series": "6 Series",
        "7 Series": "7 Series",
    },
    "Hyundai": {
        "Elite i20": "Elite i20",
        "Grand i10 Nios": "Grand i10 Nios",
        "Grand i10": "Grand i10",
        "Santa Fe": "Santa Fe",
        "i20 Active": "i20 Active",
    },
    "Maruti": {
        "Wagon R": "Wagon R",
        "Swift Dzire": "Dzire",
        "Vitara Brezza": "Vitara Brezza",
        "Alto 800": "Alto 800",
        "Alto K10": "Alto K10",
        "Zen Estilo": "Estilo",
    },
    "Mercedes-Benz": {
        "New C-Class": "C-Class",
        "B Class": "B-Class",
        "GLA Class": "GLA",
    },
    "Toyota": {
        "Land Cruiser Prado": "Land Cruiser Prado",
        "Platinum Etios": "Etios",
        "Etios Liva": "Etios Liva",
        "Etios Cross": "Etios Cross",
        "Innova Crysta": "Innova Crysta",
        "Corolla Altis": "Corolla Altis",
    },
    "Mahindra": {
        "KUV 100": "KUV100",
        "TUV 300": "TUV300",
        "Renault Logan": "Logan",
        "Ssangyong Rexton": "Ssangyong Rexton",
    },
    "Tata": {
        "New Safari": "Safari",
        "Safari Storme": "Safari Storme",
        "Indica Vista": "Indica Vista",
        "Indigo CS": "Indigo CS",
        "Indigo eCS": "Indigo eCS",
    },
    "Ford": {
        "Figo Aspire": "Aspire",
        "Fiesta Classic": "Fiesta Classic",
        "Ecosport": "EcoSport",
    },
    "Fiat": {
        "Grande Punto": "Grande Punto",
        "Punto EVO": "Punto Evo",
    },
    "Chevrolet": {
        "Aveo U-VA": "Aveo U-VA",
        "Sail Hatchback": "Sail Hatchback",
    },
    "Datsun": {
        "GO Plus": "GO Plus",
    },
    "Honda": {
        "BRV": "BR-V",
    },
    "Isuzu": {
        "MU 7": "MU-7",
        "MUX": "MU-X",
    },
    "Ambassador": {
        "CLASSIC": "Classic",
    },
    "Mitsubishi": {
        "Pajero Sport": "Pajero Sport",
    },
}


class InputError(ValueError):
    """An actionable input error safe to display in the UI."""


class ArtifactError(RuntimeError):
    """A missing or incompatible fitted artifact."""


def load_artifacts(directory: Path = BASE) -> tuple[Pipeline, SimpleImputer]:
    """Load the fitted model and imputer and check their input schemas.

    Args:
        directory: Directory containing the two pickle files.

    Returns:
        The fitted model pipeline and fitted median imputer.

    Raises:
        ArtifactError: Incompatible sklearn version, files or schemas.
    """
    if sklearn.__version__ != "1.6.1":
        raise ArtifactError(
            "Модель сохранена в scikit-learn 1.6.1; "
            f"установлена {sklearn.__version__}. "
            "Запустите приложение из корня через uv run. Необходима "
            "совместимая "
            "среда."
        )
    try:
        with (directory / "model.pkl").open("rb") as file:
            model = pickle.load(file)
        with (directory / "imputer.pkl").open("rb") as file:
            imputer = pickle.load(file)
        if list(model.feature_names_in_) != MODEL_COLUMNS:
            raise ValueError("не совпадает схема входов модели")
        if list(imputer.feature_names_in_) != NUM_COLUMNS:
            raise ValueError("не совпадает схема входов импутера")
    except (
        OSError,
        ValueError,
        AttributeError,
        ImportError,
        EOFError,
        pickle.UnpicklingError,
    ) as exc:
        raise ArtifactError(
            f"Не удалось загрузить model.pkl / imputer.pkl: {exc}"
        ) from exc
    return cast(Pipeline, model), cast(SimpleImputer, imputer)


def read_dataset(split: str, directory: Path = BASE) -> pd.DataFrame:
    """Load an original dataset split.

    Args:
        split: Dataset name, either train or test.
        directory: Project directory containing the data folder.

    Returns:
        Rows from the requested CSV.

    Raises:
        ValueError: The split name is unknown.
        OSError: The dataset file cannot be read.
    """
    if split not in {"train", "test"}:
        raise ValueError("Unknown dataset split")
    return pd.read_csv(directory / "data" / f"cars_{split}.csv")


def parse_torque(value: str | float) -> tuple[float, float]:
    """Extract torque in Nm and corresponding engine speed in rpm."""
    if pd.isna(value):
        return np.nan, np.nan

    text = str(value).lower().replace(",", "").strip()
    match = TORQUE_PATTERN.fullmatch(text)

    if match is None:
        return np.nan, np.nan

    torque, unit, rpm_start, rpm_end, unit_suffix = match.groups()

    torque = float(torque)
    rpm = float(rpm_end or rpm_start) if rpm_start else np.nan

    unit = unit or unit_suffix

    if unit in ("kgm", "kg-m", "kg.m"):
        torque = torque * KGM_TO_NM if torque < 100 else np.nan

    if rpm > 10000:
        rpm = np.nan

    return torque, rpm


def parse_raw(raw: pd.DataFrame) -> pd.DataFrame:
    """Parse raw vehicle fields as in notebook task 4.

    Args:
        raw: Vehicle rows with all raw feature columns.

    Returns:
        Parsed feature columns, including the derived RPM column.
    """
    frame = raw.loc[:, RAW_COLUMNS].copy()
    for column in ["year", "km_driven", "seats"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in ["mileage", "engine", "max_power"]:
        frame[column] = (
            frame[column]
            .astype("string")
            .str.extract(NUM_PATTERN, expand=False)
            .astype(float)
        )
    frame[["torque", "max_torque_rpm"]] = pd.DataFrame(
        frame["torque"].astype("string").map(parse_torque).tolist(),
        columns=["torque", "max_torque_rpm"],
        index=frame.index,
        dtype=float,
    )
    return frame


def parse_car_name(name: str) -> tuple[str, str]:
    """Extract the brand and short model using the notebook rules."""
    name = " ".join(name.split())

    brand = next(
        (brand for brand in COMPOUND_BRANDS if name.startswith(brand + " ")),
        name.split()[0],
    )

    model_name = name[len(brand) :].strip()

    exceptions = MODEL_EXCEPTIONS.get(brand, {})

    for prefix in sorted(exceptions, key=len, reverse=True):
        if (
            model_name.casefold() == prefix.casefold()
            or model_name.casefold().startswith(prefix.casefold() + " ")
        ):
            return brand, exceptions[prefix]

    return brand, model_name.split()[0]


def car_name_columns(names: pd.Series) -> pd.DataFrame:
    """Return parsed brands and brand-qualified model keys for valid names."""
    pairs = pd.DataFrame(
        names.map(parse_car_name).tolist(),
        index=names.index,
        columns=["brand", "model"],
    )
    pairs["model"] = pairs["brand"] + " " + pairs["model"]
    return pairs


def short_model_name(model: str, brand: str) -> str:
    """Strip just the selected brand prefix from a qualified model key."""
    return model.removeprefix(f"{brand} ")


def features_from_parsed(
    parsed: pd.DataFrame, imputer: SimpleImputer
) -> pd.DataFrame:
    """Apply fitted imputation, name parsing and feature engineering."""
    frame = parsed.copy()
    frame[NUM_COLUMNS] = imputer.transform(frame[NUM_COLUMNS])
    frame["engine"] = frame["engine"].astype(int)
    frame["seats"] = frame["seats"].astype(int)
    frame[["brand", "model"]] = car_name_columns(frame["name"])
    frame = frame.drop(columns="name")
    frame["power_per_liter"] = frame["max_power"] / (frame["engine"] / 1000)
    frame["torque_per_liter"] = frame["torque"] / (frame["engine"] / 1000)
    frame["year_squared"] = (frame["year"] - 2000) ** 2
    frame["third_owner_or_more"] = (
        frame["owner"]
        .isin(["Third Owner", "Fourth & Above Owner"])
        .astype(int)
    )
    return frame.loc[:, MODEL_COLUMNS]


def prepare_features(
    raw: pd.DataFrame, imputer: SimpleImputer
) -> pd.DataFrame:
    """Parse raw vehicle rows and return model features in fitted order."""
    return features_from_parsed(parse_raw(raw), imputer)


def processed_dataset(split: str, imputer: SimpleImputer) -> pd.DataFrame:
    """Return features and target for a dataset split.

    Args:
        split: Dataset name. The train split drops duplicate features.
        imputer: Median imputer fitted during training.

    Returns:
        Processed features with the corresponding selling prices.
    """
    raw = read_dataset(split)
    if split == "train":
        raw = raw.drop_duplicates(
            subset=RAW_COLUMNS, keep="first"
        ).reset_index(drop=True)
    features = prepare_features(raw, imputer)
    return features.assign(selling_price=raw["selling_price"].to_numpy())


def read_user_csv(content: bytes, separator: str = "Авто") -> pd.DataFrame:
    """Read an uploaded UTF-8 CSV, preserving blank records and extra columns.

    Args:
        content: File content, optionally starting with a UTF-8 BOM.
        separator: Delimiter selection from the upload interface.

    Returns:
        Input rows in their original order.

    Raises:
        InputError: Oversized, empty, malformed or incompatible CSV.
    """
    if len(content) > 10 * 1024 * 1024:
        raise InputError(
            "Файл больше 10 МБ. Разделите его на несколько файлов."
        )
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InputError(
            "Нужна кодировка UTF-8. Пересохраните CSV в UTF-8 и загрузите "
            "снова."
        ) from exc
    if not text.strip():
        raise InputError(
            "Файл пуст. Скачайте пример CSV и заполните хотя бы одну строку."
        )
    try:
        delimiter = {"Запятая": ",", "Точка с запятой": ";"}.get(separator)
        if delimiter is None:
            header = text.splitlines()[0]
            delimiter = ";" if header.count(";") > header.count(",") else ","
        reader = csv.reader(
            io.StringIO(text, newline=""), delimiter=delimiter, strict=True
        )
        header = next(reader)
        if any(not name.strip() for name in header) or len(set(header)) != len(
            header
        ):
            raise InputError(
                "Названия столбцов должны быть непустыми и уникальными."
            )
        missing = [name for name in RAW_COLUMNS if name not in header]
        if missing:
            raise InputError(
                "Не хватает столбцов: "
                + ", ".join(missing)
                + ". Используйте пример CSV."
            )
        if set(RESULT_COLUMNS) & set(header):
            raise InputError(
                "В CSV уже есть столбцы autovalue_*. Переименуйте их перед "
                "новой оценкой."
            )
        rows = []
        for number, row in enumerate(reader, start=1):
            if not row:
                row = [""] * len(header)
            if len(row) != len(header):
                raise InputError(
                    f"Запись {number}: число полей {len(row)}, "
                    f"ожидалось {len(header)}. "
                    "Проверьте разделители и кавычки."
                )
            rows.append(row)
            if len(rows) > MAX_ROWS:
                raise InputError(
                    f"Лимит — {MAX_ROWS:,} строк за один запуск. "
                    "Разделите CSV на части."
                )
    except csv.Error as exc:
        raise InputError(
            f"Не удалось разобрать CSV: {exc}. "
            "Проверьте кавычки и разделители."
        ) from exc
    if not rows:
        raise InputError(
            "В файле есть только заголовок. Добавьте строки автомобилей."
        )
    return pd.DataFrame(rows, columns=header)


def _missing(value: object) -> bool:
    """Recognize null cells and textual missing-value markers."""
    return bool(pd.isna(value)) or str(value).strip().lower() in {
        "",
        "nan",
        "na",
        "n/a",
        "null",
        "none",
    }


def validate_rows(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[list[str]]]:
    """Normalize input cells and collect validation errors by row.

    Args:
        raw: Uploaded or manually entered vehicle rows.

    Returns:
        A copy of the raw feature columns and a list of messages per row.

    Raises:
        InputError: A required feature column is missing.
    """
    missing = [column for column in RAW_COLUMNS if column not in raw]
    if missing:
        raise InputError("Не хватает столбцов: " + ", ".join(missing))
    normalized = (
        raw.loc[:, RAW_COLUMNS].copy().reset_index(drop=True).astype(object)
    )
    errors: list[list[str]] = [[] for _ in range(len(raw))]
    units = {
        "mileage": r"(?:kmpl|km/kg)?",
        "engine": r"(?:cc)?",
        "max_power": r"(?:bhp)?",
    }
    for position, row in normalized.iterrows():
        for column in RAW_COLUMNS:
            value = row[column]
            if _missing(value) or (
                column == "max_power" and str(value).strip().lower() == "bhp"
            ):
                normalized.at[position, column] = np.nan
                if column in {
                    "name",
                    "fuel",
                    "seller_type",
                    "transmission",
                    "owner",
                }:
                    errors[position].append(f"{column}: заполните категорию")
                continue
            text = str(value).strip()
            normalized.at[position, column] = text
            if column == "name":
                name = " ".join(text.split())
                if len(name.split()) < 2 or name in COMPOUND_BRANDS:
                    errors[position].append(
                        "name: укажите марку и модель через пробел"
                    )
            if column in {"year", "km_driven", "seats"}:
                try:
                    number = float(text)
                    if not np.isfinite(number) or number < 0 or number > 1e12:
                        raise ValueError
                    if column in {"year", "seats"} and (
                        not number.is_integer() or number == 0
                    ):
                        raise ValueError
                except ValueError:
                    errors[position].append(
                        f"{column}: нужно конечное число от 0 до 10¹² "
                        "(год и места — положительные целые)"
                    )
            if column in units:
                if not re.fullmatch(
                    r"\d+(?:\.\d*)?\s*" + units[column], text, flags=re.I
                ):
                    errors[position].append(
                        f"{column}: неверное число или единица измерения; "
                        "десятичный разделитель — точка"
                    )
                elif (
                    column == "engine"
                    and float(re.search(NUM_PATTERN, text)[0]) < 1
                ):
                    errors[position].append(
                        "engine: объём должен быть не меньше 1 см³"
                    )
                elif float(re.search(NUM_PATTERN, text)[0]) > 1e12:
                    errors[position].append(
                        f"{column}: значение слишком велико для расчёта "
                        "(больше 10¹²)"
                    )
            if column == "torque":
                cleaned = text.lower().replace(",", "")
                if TORQUE_PATTERN.fullmatch(cleaned) is None:
                    errors[position].append(
                        "torque: используйте формат 190 Nm @ 2000 rpm, "
                        "190 Nm или оставьте поле пустым"
                    )
                elif parse_torque(text)[0] > 1e12:
                    errors[position].append(
                        "torque: значение слишком велико для расчёта (больше "
                        "10¹² Н·м)"
                    )
    return normalized, errors


def predict_rows(
    raw: pd.DataFrame,
    model: Pipeline,
    imputer: SimpleImputer,
    reference: pd.DataFrame,
    *,
    manual_torque: tuple[float | None, int | None] | None = None,
) -> pd.DataFrame:
    """Attach predictions, warnings and errors to the original records.

    Args:
        raw: Input rows in their original schema and order.
        model: Fitted prediction pipeline.
        imputer: Median imputer fitted during training.
        reference: Processed training rows used to flag unusual values.
        manual_torque: Optional Nm and RPM fields for a single manual row.
            Either value may be missing independently.

    Returns:
        All input rows and columns with the AutoValue result fields.

    Raises:
        InputError: A required feature column is missing.
    """
    normalized, errors = validate_rows(raw)
    if manual_torque is not None:
        if len(raw) != 1:
            raise InputError(
                "Раздельные поля момента доступны для одной строки."
            )
        torque_nm, rpm = manual_torque
        if torque_nm is not None and (
            not np.isfinite(torque_nm) or not 0 <= torque_nm <= 1e12
        ):
            errors[0].append(
                "Крутящий момент должен быть конечным и неотрицательным."
            )
        if rpm is not None and (type(rpm) is not int or rpm < 0):
            errors[0].append(
                "Обороты должны быть целым неотрицательным числом."
            )
    result = raw.copy().reset_index(drop=True)
    result["autovalue_row"] = np.arange(1, len(raw) + 1)
    result["autovalue_prediction"] = np.nan
    result["autovalue_status"] = "Ошибка"
    result["autovalue_message"] = ["; ".join(items) for items in errors]
    positions = [i for i, items in enumerate(errors) if not items]
    if not positions:
        return result
    selected = normalized.iloc[positions]
    parsed = parse_raw(selected)
    if manual_torque is not None:
        parsed["torque"] = np.nan if torque_nm is None else torque_nm
        parsed["max_torque_rpm"] = (
            np.nan if rpm is None or rpm > 10000 else float(rpm)
        )
    features = features_from_parsed(parsed, imputer)
    preprocessor = model.named_steps["preprocessor"]
    encoder = preprocessor.named_transformers_["cat"]
    encoded_columns = preprocessor.transformers_[1][2]
    unknown = {
        column: ~features[column].isin(categories)
        for column, categories in zip(
            encoded_columns, encoder.categories_, strict=True
        )
    }
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Found unknown categories", category=UserWarning
        )
        values = model.predict(features)
    low, high = reference[NUM_COLUMNS].min(), reference[NUM_COLUMNS].max()
    price_low, price_high = (
        reference["selling_price"].min(),
        reference["selling_price"].max(),
    )
    for offset, position in enumerate(positions):
        notices = []
        filled = parsed.loc[position, NUM_COLUMNS].isna()
        if filled.any():
            notices.append(
                "Медианы обучения: " + ", ".join(filled.index[filled])
            )
        unseen = [
            column for column in CAT_COLUMNS if unknown[column].loc[position]
        ]
        if unseen:
            notices.append(
                "Неизвестные категории (кодируются нулями): "
                + ", ".join(unseen)
            )
        outside = (features.loc[position, NUM_COLUMNS] < low) | (
            features.loc[position, NUM_COLUMNS] > high
        )
        if outside.any():
            notices.append(
                "Вне диапазона обучения: " + ", ".join(outside.index[outside])
            )
        prediction = float(values[offset])
        if not np.isfinite(prediction):
            result.at[position, "autovalue_message"] = (
                "Модель вернула нечисловой результат. Проверьте исходные "
                "значения."
            )
            continue
        result.at[position, "autovalue_prediction"] = prediction
        if prediction <= 0:
            notices.append(
                "Неправдоподобный прогноз: цена не положительна; значение "
                "сохранено без исправлений"
            )
        elif prediction < price_low or prediction > price_high:
            notices.append(
                "Прогноз вне диапазона цен обучения; значение сохранено без "
                "исправлений"
            )
        result.at[position, "autovalue_status"] = (
            "Проверить" if notices else "Готово"
        )
        result.at[position, "autovalue_message"] = "; ".join(notices)
    return result


def csv_bytes(frame: pd.DataFrame) -> bytes:
    """Encode rows as UTF-8 CSV with a byte-order mark and no index."""
    return frame.to_csv(index=False).encode("utf-8-sig")
