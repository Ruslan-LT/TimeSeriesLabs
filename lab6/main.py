"""
Лабораторна робота №6. Регресійні моделі / експоненціальне згладжування.
Рівень I, група вимог 1 (експоненціальне згладжування). Дані: реальний курс USD
(Ощадбанк, як у Лр1-5) + синтетичний ряд "квадратичний тренд + нормальний шум"
(Лр1-2) з відомим істинним трендом для верифікації.

Етапи для кожного ряду: дослідження властивостей -> вибір типу ETS (AICc shortlist ->
rolling-origin CV) -> обробка (згладжування) -> hold-out прогноз -> екстраполяція ->
KPI -> візуалізація.

Залежності: numpy, pandas, scipy, matplotlib, statsmodels, openpyxl
"""
import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox  # noqa: F401
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, adfuller

import ts_data as D
import ts_ets as S
import ts_plots as P

REAL_FILE = "Oschadbank.xlsx"
SEED = 42
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)


def header(t):
    print("\n" + "=" * 80 + f"\n{t}\n" + "=" * 80)


def properties(y):
    d = np.diff(y)
    stl = STL(pd.Series(y), period=S.PERIOD, robust=True).fit()
    ft = max(0, 1 - np.var(stl.resid) / np.var(stl.trend + stl.resid))
    fs = max(0, 1 - np.var(stl.resid) / np.var(stl.seasonal + stl.resid))
    return {"n": len(y), "mean": y.mean(), "std": y.std(), "ADF p (рівні)": adfuller(y)[1],
            "ADF p (Δ)": adfuller(d)[1], "ACF Δ lag1": acf(d, nlags=2)[1],
            "сила тренду Ft": ft, "сила сезонності Fs": fs}


def run_dataset(name, tag, y, idx, truth=None):
    header(f"РЯД: {name}")
    n = len(y)
    n_tr = int(round(2 * n / 3))                 # навчання 2/3; hold-out = 0.5 * навчання
    h_ho = n - n_tr
    # --- 1. властивості ---
    pr = properties(y)
    print("Властивості:", {k: (round(float(v), 4) if k != "n" else int(v)) for k, v in pr.items()})
    seasonal = pr["сила сезонності Fs"] > 0.3          # правило: сезонні моделі лише при Fs > 0.3
    print("-> ряд нестаціонарний (ADF p>0.05 на рівнях), тренд сильний, сезонність "
          f"{'помітна' if seasonal else 'слабка (Fs<0.3)'} -> кандидати: ETS "
          f"{'з трендом і сезонністю (Holt-Winters)' if seasonal else 'з трендом / без нього (SES, Holt, згасаючий Holt), БЕЗ сезонних'}")

    # --- 2. вибір моделі на навчальній частині ---
    spec, table, short = S.select_model(y[:n_tr], seasonal=seasonal)
    print(f"\nTop-8 кандидатів за AICc (з {len(table)} моделей):\n",
          table.drop(columns="_spec").head(8).round(3).to_string(index=False))
    print("\nShortlist: AICc -> rolling-origin CV RMSE (h=1,7,30,60):\n",
          short.drop(columns="_spec").round(3).to_string(index=False))
    print(f"=> ОБРАНО: {spec['name']}")

    # --- 3. обробка (згладжування) та діагностика ---
    res = S.fit(y[:n_tr], spec)
    fitted = np.asarray(res.fittedvalues)
    scale = float(np.mean(np.abs(np.diff(y[:n_tr]))))
    in_kpi = S.kpi(y[:n_tr], fitted, scale)
    print(f"\nПараметри: alpha={getattr(res, 'smoothing_level', np.nan):.3f}, "
          f"beta={getattr(res, 'smoothing_trend', np.nan):.3f}, "
          f"phi={getattr(res, 'damping_trend', np.nan):.3f}")
    print("KPI згладжування (навчальна вибірка):", {k: round(v, 4) for k, v in in_kpi.items()})
    print("Діагностика залишків:", {k: round(v, 4) for k, v in S.residual_tests(y[:n_tr], res).items()})
    P.plot_resid(name, y[:n_tr] - fitted, f"fig6_{tag}_resid.png")

    # --- 4. hold-out прогноз та порівняння з альтернативами ---
    fc, lo, hi = S.forecast_with_pi(res, h_ho, n_tr)
    truth_ho = y[n_tr:]
    naive = float(y[n_tr - 1])
    rows = {}
    alts = {f"ОБРАНО {spec['name']}": spec}
    for nm, sp in {"SES": dict(error="add", trend=None, damped=False, seasonal=None),
                   "Holt": dict(error="add", trend="add", damped=False, seasonal=None),
                   "Holt (згасаючий)": dict(error="add", trend="add", damped=True, seasonal=None),
                   "Holt-Winters (add, 7) [для порівняння]": dict(error="add", trend="add",
                                                                 damped=False, seasonal="add")}.items():
        alts[nm] = sp
    best_aicc = table.iloc[0]["_spec"]
    alts[f"кращий за AICc {best_aicc['name']}"] = best_aicc
    rmse_naive = S.kpi(truth_ho, np.full(h_ho, naive), scale)["RMSE"]
    for nm, sp in alts.items():
        if nm.startswith("ОБРАНО"):
            f_, l_, u_ = fc, lo, hi
        else:
            f_, l_, u_ = S.forecast_with_pi(S.fit(y[:n_tr], sp), h_ho, n_tr)
        k = S.kpi(truth_ho, f_, scale)
        k["U2 vs Naive"] = k["RMSE"] / rmse_naive
        k["покриття 95% ІД"] = float(np.mean((truth_ho >= l_) & (truth_ho <= u_)))
        k["напівширина ІД (сер.)"] = float(np.mean((u_ - l_) / 2))
        rows[nm] = k
    k = S.kpi(truth_ho, np.full(h_ho, naive), scale)
    k["U2 vs Naive"] = 1.0
    rows["Naive"] = k
    print(f"\nHOLD-OUT: навчання {n_tr} дн., прогноз {h_ho} дн. (0.5 довжини навчальної вибірки)")
    print(pd.DataFrame(rows).T.round(3).to_string())
    if truth is not None:
        print(f"[верифікація] RMSE обраної моделі до ІСТИННОГО тренду на hold-out: "
              f"{np.sqrt(np.mean((fc - truth[n_tr:n]) ** 2)):.3f} (порівняння з істинним трендом без шуму)")

    # --- 5. екстраполяція на повній вибірці ---
    res_full = S.fit(y, spec)
    ext = {}
    print(f"\nЕКСТРАПОЛЯЦІЯ (повна вибірка n={n}, {spec['name']}):")
    for f in (0.5, 1.0):
        h = int(round(f * n))
        ext[f] = S.forecast_with_pi(res_full, h, n)
        m, l, u = ext[f]
        print(f"  {f}·n ({h} дн.): прогноз {m[-1]:.3f}  95% ІД [{l[-1]:.3f}; {u[-1]:.3f}] "
              f"(ост. значення ряду {y[-1]:.3f})")
        if truth is not None:
            full_truth = D_truth(n + h)
            print(f"      [верифікація] істинний тренд у кінці горизонту: {full_truth[-1]:.3f}; "
                  f"RMSE прогнозу до тренду: {np.sqrt(np.mean((m - full_truth[n:]) ** 2)):.3f}")

    P.plot_overview(tag, name, idx, y, n_tr, fitted, {"fc": fc, "lo": lo, "hi": hi, "naive": naive},
                    ext, short, spec["name"], f"fig6_{tag}_overview.png")
    return rows


def D_truth(m):
    t = np.arange(m)
    return 0.0001 * t ** 2 + 0.02 * t + 5.0


def main():
    raw = D.load_usd(REAL_FILE)
    df, _ = D.to_daily(raw)
    header(f"ДАНІ: {len(df)} календарних днів, {df.index.min().date()} - {df.index.max().date()}")
    for c, tag in zip(df.columns, ("buy", "sell", "nbu")):
        run_dataset(f"{c} (реальні дані USD)", tag, df[c].to_numpy(), df.index)
    rng = np.random.default_rng(SEED)
    n = len(df)
    y_syn = D_truth(n) + rng.normal(0, 2.0, n)
    run_dataset("Синтетика: квадратичний тренд + нормальний шум (σ=2)", "synth", y_syn,
                df.index, truth=D_truth(n * 2))


if __name__ == "__main__":
    main()