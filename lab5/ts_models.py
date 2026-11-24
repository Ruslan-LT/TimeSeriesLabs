"""Прогнозні моделі єдиного інтерфейсу: fit(y) -> self, forecast(h) -> np.ndarray,
interval(h) -> (lo, hi) | None.

Ковзне вікно / згладжування: Naive, Drift, SMA(w), EMA(alpha), Holt.
Автокореляційні: ARIMA(p,d,q).
Статистичне навчання (Лр2-3): PolyLSM (МНК, степінь за крос-валідацією), KalmanAB (alfa-beta / alfa-beta-gamma)."""
import warnings

import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing

import ts_kalman as K

warnings.filterwarnings("ignore")


class Naive:
    name = "Naive"

    def fit(self, y):
        self.last = float(y[-1])
        return self

    def forecast(self, h):
        return np.full(h, self.last)

    def interval(self, h):
        return None


class Drift(Naive):
    """Випадкове блукання зі зсувом: y_T + h * (y_T - y_1)/(T - 1)."""
    name = "Drift"

    def fit(self, y):
        self.last = float(y[-1])
        self.slope = float((y[-1] - y[0]) / (len(y) - 1))
        return self

    def forecast(self, h):
        return self.last + self.slope * np.arange(1, h + 1)


class SMA(Naive):
    """Просте ковзне середнє: прогноз = середнє останніх w значень (рівень)."""

    def __init__(self, w=7):
        self.w = w
        self.name = f"SMA({w})"

    def fit(self, y):
        self.last = float(np.mean(y[-self.w:]))
        return self


class EMA(Naive):
    """Експоненційне згладжування; alpha=None - оцінюється мінімізацією SSE
    одно-крокових помилок (statsmodels)."""

    def __init__(self, alpha=None):
        self.alpha = alpha
        self.name = "EMA" if alpha is None else f"EMA({alpha:.2f})"

    def fit(self, y):
        m = SimpleExpSmoothing(np.asarray(y, float), initialization_method="estimated")
        r = m.fit(smoothing_level=self.alpha) if self.alpha else m.fit()
        self.alpha_fit = float(r.params["smoothing_level"])
        self.last = float(r.forecast(1)[0])
        return self


class Holt:
    """Лінійне експоненційне згладжування (рівень + тренд) із загасанням."""
    name = "Holt"

    def fit(self, y):
        self.r = ExponentialSmoothing(np.asarray(y, float), trend="add", damped_trend=True,
                                      initialization_method="estimated").fit()
        return self

    def forecast(self, h):
        return np.asarray(self.r.forecast(h))

    def interval(self, h):
        return None


class ARIMAModel:
    def __init__(self, order=(1, 1, 1), drift=True):
        self.order, self.drift = order, drift
        self.name = f"ARIMA{order}" + ("+drift" if drift else "")

    def fit(self, y):
        trend = "t" if (self.drift and self.order[1] == 1) else "n"
        self.res = ARIMA(np.asarray(y, float), order=self.order, trend=trend).fit()
        return self

    def forecast(self, h):
        return np.asarray(self.res.forecast(h))

    def interval(self, h):
        ci = np.asarray(self.res.get_forecast(h).conf_int(alpha=0.05))
        return ci[:, 0], ci[:, 1]


def choose_degree(y, max_deg=4, origins=(0.5, 0.6, 0.7, 0.8), h_frac=0.2):
    n, h = len(y), max(int(h_frac * len(y)), 1)
    t = np.linspace(-1, 1, n)
    best = (np.inf, 1)
    for d in range(1, max_deg + 1):
        errs = []
        for o in origins:
            k = int(o * n)
            c = np.polyfit(t[:k], y[:k], d)
            errs.append(np.sqrt(np.mean((y[k:k + h] - np.polyval(c, t[k:k + h])) ** 2)))
        best = min(best, (float(np.mean(errs)), d))
    return best[1]


class PolyLSM:
    """Поліноміальна МНК-регресія (Лр2): степінь за часовою крос-валідацією,
    екстраполяція полінома. (Чисто детермінований тренд.)"""
    name = "PolyLSM"

    def __init__(self, deg=None):
        self.deg = deg

    def fit(self, y):
        y = np.asarray(y, float)
        self.n = len(y)
        self.d = self.deg or choose_degree(y)
        self.coef = np.polyfit(np.linspace(-1, 1, self.n), y, self.d)
        self.name = f"PolyLSM(deg={self.d})"
        return self

    def forecast(self, h):
        step = 2.0 / (self.n - 1)
        t = -1 + step * np.arange(self.n, self.n + h)
        return np.polyval(self.coef, t)

    def interval(self, h):
        return None


class KalmanAB:
    """Фільтр Калмана alfa-beta (m=2) або alfa-beta-gamma (m=3) із Лр3;
    прогноз = екстраполяція кінцевого стану."""

    def __init__(self, m=2):
        self.m = m
        self.name = "Kalman alfa-beta" if m == 2 else "Kalman alfa-beta-gamma"

    def fit(self, y):
        y = np.asarray(y, float)
        R = K.estimate_R(y)
        q = K.ml_q(y, self.m, R)
        _, self.x, _, _ = K.run(y, self.m, R, q)
        return self

    def forecast(self, h):
        return K.extrapolate(self.x, self.m, h)

    def interval(self, h):
        return None