"""Завантаження, препроцесінг та формування вікон для часового ряду курсу валют."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller

COLS = ["date", "time", "buy", "sell", "nbu"]  # Дата, Час, Купівля, Продаж, НБУ


def load_series(path: str, target: str = "sell", agg: str = "mean") -> pd.Series:
    """Читає Oschadbank.xlsx -> регулярний денний ряд (без пропусків)."""
    df = pd.read_excel(path).iloc[:, :5]
    df.columns = COLS

    d = df["date"]
    if not pd.api.types.is_datetime64_any_dtype(d):
        d = pd.to_datetime(d.astype(str).str.strip(), format="%d.%m.%Y", errors="coerce")
    df["date"] = d
    for c in ("buy", "sell", "nbu"):
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", "."), errors="coerce")
    df["time"] = df["time"].astype(str)
    df = df.dropna(subset=["date", target])

    # у деякі дні є кілька записів (00:00:00 і внутрішньоденні) -> один запис на день
    df = df.sort_values(["date", "time"])
    g = df.groupby("date")[target]
    daily = g.mean() if agg == "mean" else g.last()

    # вихідні/свята відсутні -> регулярна денна сітка + forward fill
    daily = daily.asfreq("D").ffill()
    daily.name = target
    return daily


def analyze(series: pd.Series, period: int = 7):
    """Властивості ряду: тест ADF + декомпозиція (тренд / сезонність / залишок)."""
    adf_stat, adf_p, *_ = adfuller(series.values)
    dec = seasonal_decompose(series, model="additive", period=period)
    return {"adf_stat": adf_stat, "adf_p": adf_p}, dec


def make_windows(arr: np.ndarray, lookback: int):
    """arr (n,) -> X (n-lookback, lookback, 1), y (n-lookback,)."""
    X = np.stack([arr[i - lookback:i] for i in range(lookback, len(arr))])
    y = arr[lookback:]
    return X[..., None], y


def prepare(series: pd.Series, lookback: int, train_frac: float, val_frac: float):
    """Хронологічний поділ + масштабування (scaler вчиться ТІЛЬКИ на train)."""
    values = series.values.reshape(-1, 1).astype("float64")
    n = len(values)
    i_tr, i_va = int(n * train_frac), int(n * (train_frac + val_frac))

    scaler = MinMaxScaler().fit(values[:i_tr])
    scaled = scaler.transform(values).ravel()

    X, y = make_windows(scaled, lookback)
    idx = np.arange(lookback, n)  # індекс цільової точки кожного вікна
    m_tr, m_va, m_te = idx < i_tr, (idx >= i_tr) & (idx < i_va), idx >= i_va
    return {
        "scaler": scaler, "scaled": scaled, "i_tr": i_tr, "i_va": i_va,
        "X_tr": X[m_tr], "y_tr": y[m_tr],
        "X_va": X[m_va], "y_va": y[m_va],
        "X_te": X[m_te], "y_te": y[m_te],
        "idx_te": idx[m_te],
    }
