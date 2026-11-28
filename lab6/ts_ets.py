"""Експоненціальне згладжування (сімейство ETS): побудова кандидатів, вибір моделі,
показники якості (KPI) та прогноз із довірчими інтервалами.

Модель ETS(E,T,S): E - тип похибки (add/mul), T - тренд (none/add/mul, damped),
S - сезонність (none/add/mul). Окремі випадки: SES = ETS(A,N,N), Holt = ETS(A,A,N),
згасаючий Holt = ETS(A,Ad,N), Holt-Winters = ETS(A,A,A)."""
import itertools
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

warnings.filterwarnings("ignore")
PERIOD = 7


def spec_name(err, trend, damped, seas):
    t = "N" if trend is None else (trend[0].upper() + ("d" if damped else ""))
    s = "N" if seas is None else seas[0].upper()
    return f"ETS({err[0].upper()},{t},{s})"


def candidates(seasonal=False):
    """Комбінації ETS: 2 типи похибки x 5 типів тренду (x 3 типи сезонності, якщо
    дослідження властивостей виявило сезонність: seasonal=True) -> 10 або 30 моделей."""
    out = []
    seas_opts = (None, "add", "mul") if seasonal else (None,)
    for err, (trend, damped), seas in itertools.product(
            ("add", "mul"), ((None, False), ("add", False), ("add", True),
                             ("mul", False), ("mul", True)), seas_opts):
        out.append({"error": err, "trend": trend, "damped": damped, "seasonal": seas,
                    "name": spec_name(err, trend, damped, seas)})
    return out


def fit(y, spec):
    kw = dict(error=spec["error"], trend=spec["trend"], damped_trend=spec["damped"],
              seasonal=spec["seasonal"])
    if spec["seasonal"]:
        kw["seasonal_periods"] = PERIOD
    return ETSModel(pd.Series(np.asarray(y, float)), **kw).fit(disp=False, maxiter=500)


def fit_all(y, seasonal=False):
    """Навчання всіх кандидатів; повертає таблицю критеріїв (AICc, BIC, RMSE...)."""
    rows = []
    for spec in candidates(seasonal):
        try:
            r = fit(y, spec)
            if not np.isfinite(r.aicc):
                continue
            err = np.asarray(y, float) - np.asarray(r.fittedvalues)   # похибка у шкалі даних
            rows.append({"модель": spec["name"], "AICc": r.aicc, "BIC": r.bic,
                         "RMSE (навч.)": float(np.sqrt(np.mean(err ** 2))),
                         "alpha": float(r.smoothing_level) if hasattr(r, "smoothing_level") else np.nan,
                         "_spec": spec})
        except Exception:
            continue
    return pd.DataFrame(rows).sort_values("AICc").reset_index(drop=True)


def rolling_cv(y, spec, origins, horizons=(1, 7, 30, 60)):
    """Rolling-origin: навчання на y[:o], прогноз на max(h); середній RMSE за горизонтами
    (1, 7, 30, 60 днів - враховує і короткі, і довші горизонти екстраполяції)."""
    errs = []
    hmax = max(horizons)
    for o in origins:
        try:
            fc = np.asarray(fit(y[:o], spec).forecast(hmax))
        except Exception:
            return np.inf
        errs.append([y[o - 1 + h] - fc[h - 1] for h in horizons])
    errs = np.array(errs)
    return float(np.mean(np.sqrt(np.mean(errs ** 2, axis=0))))


def select_model(y, top=5, origins=None, seasonal=False):
    """Двоетапний вибір: (1) shortlist за AICc; (2) серед shortlist - за rolling-origin RMSE."""
    table = fit_all(y, seasonal)
    short = table.head(top).copy()
    if origins is None:
        n = len(y)
        origins = list(range(int(0.4 * n), n - 60, 6))   # origin + 60 <= n
    short["CV RMSE"] = [rolling_cv(y, s, origins) for s in short["_spec"]]
    # серед моделей, чий CV RMSE не гірший за мінімальний більш ніж на 1%, беремо найменший AICc
    near = short[short["CV RMSE"] <= 1.01 * short["CV RMSE"].min()]
    best = near.sort_values("AICc").iloc[0]
    return best["_spec"], table, short


# ============================== KPI ==========================================
def kpi(y_true, y_pred, scale):
    e = np.asarray(y_true) - np.asarray(y_pred)
    return {"RMSE": float(np.sqrt(np.mean(e ** 2))), "MAE": float(np.mean(np.abs(e))),
            "MAPE %": float(np.mean(np.abs(e / y_true)) * 100), "ME (зсув)": float(np.mean(e)),
            "MASE": float(np.mean(np.abs(e)) / scale)}


def forecast_with_pi(res, h, n):
    pr = res.get_prediction(start=n, end=n + h - 1).summary_frame(alpha=0.05)
    return (pr["mean"].to_numpy(), pr["pi_lower"].to_numpy(), pr["pi_upper"].to_numpy())


def residual_tests(y, res):
    r = np.asarray(y, float) - np.asarray(res.fittedvalues)       # залишки у шкалі даних
    return {"Ljung-Box p (10)": float(acorr_ljungbox(r, lags=[10])["lb_pvalue"].iloc[0]),
            "Jarque-Bera p": float(stats.jarque_bera(r)[1]), "mean resid": float(r.mean()),
            "t(mean)": float(r.mean() / (r.std(ddof=1) / np.sqrt(len(r))))}