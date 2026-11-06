"""Модуль завантаження та підготовки даних (реальний курс USD, Ощадбанк)."""
import os

import pandas as pd

COLUMNS = ["Купівля", "Продаж", "Нбу"]


def _to_number(s):
    return pd.to_numeric(s.astype(str).str.replace(",", ".").str.replace(" ", ""),
                         errors="coerce")


def load_usd(path, columns=COLUMNS):
    """Читає xlsx-архів Ощадбанку: хронологічний порядок, один запис на день
    (останній за часом), індекс - дата."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Файл '{path}' не знайдено")
    df = pd.read_excel(path)
    dt = pd.to_datetime(df["Дата"].astype(str) + " " + df["Час"].astype(str),
                        format="%d.%m.%Y %H:%M:%S", errors="coerce")
    df = df.assign(dt=dt).dropna(subset=["dt"]).sort_values("dt")
    df = df.drop_duplicates(subset="Дата", keep="last").set_index("dt")
    out = df[columns].apply(_to_number).dropna(how="all")
    out.index = out.index.normalize()
    return out


def to_daily(df):
    """Регулярна календарна сітка (1 день): пропущені дні заповнюються
    попереднім значенням (курс діє до наступної зміни).
    Повертає (дані, маска заповнених днів)."""
    full = pd.date_range(df.index.min(), df.index.max(), freq="D")
    filled = pd.Series(~full.isin(df.index), index=full, name="filled")
    return df.reindex(full).ffill(), filled