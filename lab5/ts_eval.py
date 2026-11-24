"""Оцінювання якості прогнозів, rolling-origin перевірка, оптимізація параметрів
алгоритмів ковзного вікна / ARIMA та тест Дібольда-Маріано."""
import numpy as np
import pandas as pd
from scipy import stats

import ts_models as M

HORIZONS = (1, 7, 30, 60)


# =========================== Показники якості ===============================
def forecast_metrics(y_true, y_pred, scale):
    """RMSE, MAE, MAPE, ME (зсув), MASE (MAE / MAE наївного 1-кроку на навчальній вибірці)."""
    e = np.asarray(y_true) - np.asarray(y_pred)
    return {"RMSE": float(np.sqrt(np.mean(e ** 2))), "MAE": float(np.mean(np.abs(e))),
            "MAPE %": float(np.mean(np.abs(e / y_true)) * 100), "ME": float(np.mean(e)),
            "MASE": float(np.mean(np.abs(e)) / scale)}


def scale_naive(y):
    return float(np.mean(np.abs(np.diff(y))))


# ============================ Backtest (група 1) ============================
def backtest(factories, y, train_frac=1 / 3, fracs=(0.5, 1.0, 1.5, 2.0)):
    """Навчання на першій третині; прогноз на 0.5/1.0/1.5/2.0 довжини навчальної
    вибірки (для train_frac=1/3 це 'рівно' до кінця ряду). Повертає таблицю метрик
    та траєкторії прогнозів."""
    n_tr = int(round(len(y) * train_frac))
    h_max = int(round(max(fracs) * n_tr))
    h_max = min(h_max, len(y) - n_tr)
    scale = scale_naive(y[:n_tr])
    rows, paths = [], {}
    for name, make in factories.items():
        m = make().fit(y[:n_tr])
        fc = m.forecast(h_max)
        iv = m.interval(h_max)
        paths[name] = (fc, iv)
        for f in fracs:
            h = min(int(round(f * n_tr)), h_max)
            met = forecast_metrics(y[n_tr:n_tr + h], fc[:h], scale)
            if iv is not None:
                inside = (y[n_tr:n_tr + h] >= iv[0][:h]) & (y[n_tr:n_tr + h] <= iv[1][:h])
                met["покриття 95% ІД"] = float(inside.mean())
            rows.append({"модель": name, "горизонт": f"{f}×({h} дн.)", **met})
    return pd.DataFrame(rows), paths, n_tr


# ========================= Rolling-origin (R&D) =============================
def rolling_origin(factories, y, origins, horizons=HORIZONS):
    """Для кожного origin: навчання на y[:o], прогноз на max(horizons) кроків.
    Повертає {модель: {'err': (n_orig, n_h), 'dpred', 'dtrue'}}."""
    hmax = max(horizons)
    res = {n: {"err": [], "dpred": [], "dtrue": []} for n in factories}
    for o in origins:
        for name, make in factories.items():
            fc = make().fit(y[:o]).forecast(hmax)
            idx = [h - 1 for h in horizons]
            truth = y[o - 1 + np.array(horizons)]
            res[name]["err"].append(truth - fc[idx])
            res[name]["dpred"].append(fc[idx] - y[o - 1])
            res[name]["dtrue"].append(truth - y[o - 1])
    return {n: {k: np.array(v) for k, v in d.items()} for n, d in res.items()}


def summarize(res, y, horizons=HORIZONS, naive="Naive"):
    """Таблиця KPI за горизонтами: RMSE, MAE, MASE, Theil U2 (відносно Naive),
    зсув ME, точність напрямку DA."""
    scale = scale_naive(y)
    rows = []
    for name, d in res.items():
        for j, h in enumerate(horizons):
            e = d["err"][:, j]
            rmse_n = np.sqrt(np.mean(res[naive]["err"][:, j] ** 2))
            # DA (точність напрямку) має сенс лише для прогнозів, що змінюються;
            # для "плоских" (Naive, EMA(α=1), ARIMA(0,1,0)) напрямку немає -> NaN
            nz = (d["dtrue"][:, j] != 0) & (np.abs(d["dpred"][:, j]) > 1e-9)
            da = float(np.mean(np.sign(d["dpred"][nz, j]) == np.sign(d["dtrue"][nz, j]))) \
                if nz.sum() >= 5 else np.nan
            rows.append({"модель": name, "h": h, "RMSE": np.sqrt(np.mean(e ** 2)),
                         "MAE": np.mean(np.abs(e)), "MASE": np.mean(np.abs(e)) / scale,
                         "U2": np.sqrt(np.mean(e ** 2)) / rmse_n, "ME": np.mean(e), "DA": da})
    return pd.DataFrame(rows)


def dm_test(e1, e2, lag=0):
    """Тест Дібольда-Маріано (квадратична втрата, Newey-West). H0: однакова точність.
    Повертає (статистика, p-value); від'ємна статистика - перша модель краща."""
    d = np.asarray(e1) ** 2 - np.asarray(e2) ** 2
    if np.allclose(d, 0):
        return 0.0, 1.0                      # прогнози ідентичні
    n = len(d)
    dm = d - d.mean()
    var = np.sum(dm ** 2) / n
    for k in range(1, lag + 1):
        var += 2 * (1 - k / (lag + 1)) * np.sum(dm[k:] * dm[:-k]) / n
    if var <= 0:
        return np.nan, np.nan
    stat = d.mean() / np.sqrt(var / n)
    return float(stat), float(2 * (1 - stats.norm.cdf(abs(stat))))


# ============== Оптимізація параметрів (група 2) ============================
def _objective(pred_levels_fn, y, origins, horizons):
    """Середній RMSE за горизонтами для прогнозу рівня (константа) pred_levels_fn(o)."""
    errs = []
    for o in origins:
        lvl = pred_levels_fn(o)
        truth = y[o - 1 + np.array(horizons)]
        errs.append(truth - lvl)
    errs = np.array(errs)
    return float(np.mean(np.sqrt(np.mean(errs ** 2, axis=0))))


def optimize_sma(y, origins, horizons=HORIZONS, windows=range(1, 61)):
    cs = np.concatenate([[0.0], np.cumsum(y)])
    curve = {}
    for w in windows:
        curve[w] = _objective(lambda o: (cs[o] - cs[o - w]) / w, y, origins, horizons)
    best = min(curve, key=curve.get)
    return best, curve


def _ema_series(y, alpha):
    out = np.empty(len(y))
    out[0] = y[0]
    for t in range(1, len(y)):
        out[t] = alpha * y[t] + (1 - alpha) * out[t - 1]
    return out


def optimize_ema(y, origins, horizons=HORIZONS, alphas=np.logspace(-2, 0, 41)):
    curve = {}
    for a in alphas:
        lv = _ema_series(y, a)
        curve[float(a)] = _objective(lambda o: lv[o - 1], y, origins, horizons)
    best = min(curve, key=curve.get)
    return best, curve


def arima_grid(y_train, p_max=3, q_max=3):
    """Підбір порядку ARIMA(p,1,q) (d=1 за ADF з Лр4) із зсувом / без: BIC на навчальній вибірці."""
    rows = []
    for p in range(p_max + 1):
        for q in range(q_max + 1):
            for drift in (False, True):
                try:
                    m = M.ARIMAModel((p, 1, q), drift).fit(y_train)
                    rows.append({"p": p, "q": q, "drift": drift, "AIC": m.res.aic,
                                 "BIC": m.res.bic})
                except Exception:
                    pass
    return pd.DataFrame(rows).sort_values("BIC").reset_index(drop=True)


def optimize_arima(y, origins, horizons=HORIZONS, top=3):
    """Двоетапна оптимізація: (1) відбір кандидатів за BIC на першому навчальному
    відрізку; (2) вибір серед топ-N за rolling-origin RMSE на горизонтах."""
    grid = arima_grid(y[:origins[0]])
    cands = grid.head(top)
    scores = {}
    for _, r in cands.iterrows():
        order, drift = (int(r.p), 1, int(r.q)), bool(r.drift)
        res = rolling_origin({"x": lambda o=order, d=drift: M.ARIMAModel(o, d)}, y, origins,
                             horizons)
        scores[(order, drift)] = float(np.mean(np.sqrt(np.mean(res["x"]["err"] ** 2, axis=0))))
    best = min(scores, key=scores.get)
    return best, grid, scores