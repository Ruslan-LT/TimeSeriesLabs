"""
Лабораторна робота №5. Алгоритми ковзного вікна для обробки Time Series.
Рівень II (група вимог 1 + 2). Дані: реальний курс USD (Ощадбанк), як у Лр1-4.

Група 1: дослідження властивостей -> вибір алгоритмів (SMA, EMA, Holt, ARIMA, ...)
         -> екстраполяція на 0.5 / 1.0 / 1.5 / 2.0 інтервалу спостереження
         -> показники якості (RMSE, MAE, MAPE, MASE, ME, покриття ІД).
Група 2: оптимізація параметрів (вікно SMA, alpha EMA, порядок ARIMA) за rolling-origin
         крос-валідацією; порівняння з методами статистичного навчання (МНК-поліном,
         Калман alfa-beta / alfa-beta-gamma) за KPI (RMSE, MASE, Theil U2, DA, тест
         Дібольда-Маріано); рекомендації.

Залежності: numpy, pandas, scipy, matplotlib, statsmodels, openpyxl
"""
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf, adfuller, pacf

import ts_data as D
import ts_eval as E
import ts_models as M
import ts_plots as P

warnings.filterwarnings("ignore")
REAL_FILE = "Oschadbank.xlsx"
HORIZONS = E.HORIZONS
OPT_ORIGINS = list(range(121, 182, 3))      # оптимізація параметрів (цілі до дня 241)
TEST_ORIGINS = list(range(241, 304, 3))     # незалежна перевірка (цілі від дня 242)
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)


def header(t):
    print("\n" + "=" * 80 + f"\n{t}\n" + "=" * 80)


def arima_factory(order, drift):
    return lambda: M.ARIMAModel(order, drift)


def main():
    t0 = time.time()
    raw = D.load_usd(REAL_FILE)
    df, filled = D.to_daily(raw)
    n = len(df)
    cols = list(df.columns)
    header("1. ДАНІ")
    print(f"{n} календарних днів ({df.index.min().date()} - {df.index.max().date()}), "
          f"із них {int(filled.sum())} заповнені попереднім значенням")

    # ------------------ 2. Властивості (підстава вибору алгоритмів) ------------------
    header("2. ВЛАСТИВОСТІ ДАНИХ (визначають клас моделей)")
    rows = {}
    for c in cols:
        y = df[c].to_numpy()
        d = np.diff(y)
        a, p = acf(d, nlags=5), pacf(d, nlags=5, method="ywm")
        rows[c] = {"ADF p (рівні)": adfuller(y)[1], "ADF p (Δ)": adfuller(d)[1],
                   "ACF Δ lag1": a[1], "ACF Δ lag2": a[2], "PACF Δ lag1": p[1],
                   "PACF Δ lag2": p[2], "Ljung-Box p (Δ, 10)": acorr_ljungbox(d, lags=[10])
                   ["lb_pvalue"].iloc[0]}
    print(pd.DataFrame(rows).round(4).to_string())
    print("Висновок: рівні нестаціонарні, різниці стаціонарні -> d=1; ACF/PACF різниць "
          "затухають після лагу 1-2 -> малі p, q.")

    # --------------------- 3. Вибір ARIMA (BIC) на всіх даних -------------------------
    header("3. ВИБІР ПОРЯДКУ ARIMA(p,1,q) ЗА BIC (повна вибірка, для екстраполяції)")
    full_orders = {}
    for c in cols:
        g = E.arima_grid(df[c].to_numpy())
        full_orders[c] = ((int(g.p[0]), 1, int(g.q[0])), bool(g.drift[0]))
        print(f"\n{c}: топ-5 за BIC\n", g.head(5).round(2).to_string(index=False))
        print(f"=> обрано {full_orders[c]}")
    best_c = cols[0]
    order, drift = full_orders[best_c]
    m = M.ARIMAModel(order, drift).fit(df[best_c].to_numpy())
    lb = acorr_ljungbox(np.asarray(m.res.resid)[1:], lags=[10])["lb_pvalue"].iloc[0]
    print(f"\nДіагностика залишків {m.name} ({best_c}): Ljung-Box p(10)={lb:.3f} "
          f"({'залишки некорельовані' if lb > 0.05 else 'залишкова автокореляція'}); "
          f"σ залишків={np.std(np.asarray(m.res.resid)[1:]):.4f}")
    P.plot_smoothing(df, "fig5_smoothing.png")
    P.plot_arima_diag(df[best_c].to_numpy(), order, drift, "fig5_arima_diag.png", best_c)

    # ------------------ 4. Backtest: 0.5/1/1.5/2 (група 1) -----------------------------
    header("4. BACKTEST: навчання на 1/3 вибірки, прогноз на 0.5/1.0/1.5/2.0 її довжини")
    n_tr = int(round(n / 3))
    paths_by_col = {}
    for c in cols:
        y = df[c].to_numpy()
        g = E.arima_grid(y[:n_tr])
        o, dr = (int(g.p[0]), 1, int(g.q[0])), bool(g.drift[0])
        fac = {"Naive": M.Naive, "Drift": M.Drift, "SMA(7)": lambda: M.SMA(7),
               "EMA": M.EMA, "Holt": M.Holt, "ARIMA (BIC)": arima_factory(o, dr),
               "PolyLSM": M.PolyLSM, "Kalman alfa-beta": lambda: M.KalmanAB(2),
               "Kalman alfa-beta-gamma": lambda: M.KalmanAB(3)}
        tab, paths, n_tr = E.backtest(fac, y)
        paths_by_col[c] = paths
        print(f"\n--- {c} (навчання {n_tr} днів, ARIMA за BIC: {o}, drift={dr}) ---")
        piv = tab.pivot(index="модель", columns="горизонт", values="RMSE")
        piv = piv[sorted(piv.columns, key=lambda s: float(s.split("×")[0]))]
        print("RMSE за горизонтами:\n", piv.round(3).to_string())
        piv2 = tab.pivot(index="модель", columns="горизонт", values="MAPE %")
        print("\nMAPE, %:\n", piv2[piv.columns].round(2).to_string())
        piv3 = tab.pivot(index="модель", columns="горизонт", values="MASE")
        print("\nMASE (за навчальною шкалою Naive 1-кроку):\n", piv3[piv.columns].round(1).to_string())
        cov = tab.dropna(subset=["покриття 95% ІД"])
        print("\nПокриття 95% довірчого інтервалу ARIMA:",
              {r["горизонт"]: round(r["покриття 95% ІД"], 2) for _, r in cov.iterrows()})
    P.plot_backtest(df, paths_by_col, n_tr, "fig5_backtest.png")

    # ------------------ 5. Екстраполяція на повній вибірці --------------------------
    header("5. ЕКСТРАПОЛЯЦІЯ НА 0.5 / 1.0 / 1.5 / 2.0 ІНТЕРВАЛУ СПОСТЕРЕЖЕННЯ (повна вибірка)")
    hs = {f: int(round(f * n)) for f in (0.5, 1.0, 1.5, 2.0)}
    fc_by_col = {}
    for c in cols:
        y = df[c].to_numpy()
        o, dr = full_orders[c]
        fac = {"Drift": M.Drift, "Holt": M.Holt, f"ARIMA{o}{'+d' if dr else ''}":
               arima_factory(o, dr), "PolyLSM": M.PolyLSM,
               "Kalman alfa-beta": lambda: M.KalmanAB(2),
               "Kalman alfa-beta-gamma": lambda: M.KalmanAB(3)}
        fc_by_col[c] = {}
        tab = {}
        for name, make in fac.items():
            mod = make().fit(y)
            hmax = max(hs.values())
            fc, iv = mod.forecast(hmax), mod.interval(hmax)
            fc_by_col[c][mod.name if hasattr(mod, "name") else name] = (fc, iv)
            tab[mod.name] = {f"{f}×n ({h} дн.)": fc[h - 1] for f, h in hs.items()}
            if iv is not None:
                tab[mod.name + " [ПІ ±]"] = {f"{f}×n ({h} дн.)": (iv[1][h - 1] - iv[0][h - 1]) / 2
                                              for f, h in hs.items()}
        print(f"\n--- {c}: останнє значення {y[-1]:.3f}; діапазон історії "
              f"[{y.min():.2f}; {y.max():.2f}] ---")
        print(pd.DataFrame(tab).T.round(2).to_string())
    P.plot_extrapolation(df, fc_by_col, "fig5_extrapolation.png")

    # ------------------ 6. Група 2: оптимізація параметрів --------------------------
    header(f"6. ОПТИМІЗАЦІЯ ПАРАМЕТРІВ (rolling-origin, origins {OPT_ORIGINS[0]}..{OPT_ORIGINS[-1]}, "
           f"горизонти {HORIZONS})")
    tuned, curves, grids = {}, {}, {}
    for c in cols:
        y = df[c].to_numpy()
        w, cw = E.optimize_sma(y, OPT_ORIGINS)
        a, ca = E.optimize_ema(y, OPT_ORIGINS)
        (o, dr), grid, scores = E.optimize_arima(y, OPT_ORIGINS)
        tuned[c] = {"w": w, "alpha": a, "order": o, "drift": dr}
        curves[c] = (w, cw, a, ca)
        grids[c] = grid
        print(f"{c}: SMA w*={w} (CV-RMSE {cw[w]:.4f}; w=7: {cw[7]:.4f}) | "
              f"EMA α*={a:.3f} (CV-RMSE {ca[a]:.4f}) | ARIMA*: {o}, drift={dr} "
              f"(кандидати за BIC -> CV-RMSE: { {f'{k[0]}{"+d" if k[1] else ""}': round(v, 4) for k, v in scores.items()} })")
    P.plot_optimization(curves, grids, "fig5_optimization.png")

    # ------------------ 7. Порівняння на незалежних origins ---------------------------
    header(f"7. ПОРІВНЯННЯ МЕТОДІВ (незалежні origins {TEST_ORIGINS[0]}..{TEST_ORIGINS[-1]}, "
           f"n={len(TEST_ORIGINS)}; KPI: RMSE, MASE, Theil U2, DA)")
    tabs, allres = {}, {}
    for c in cols:
        y = df[c].to_numpy()
        tu = tuned[c]
        g0 = E.arima_grid(y[:OPT_ORIGINS[0]])
        o0, d0 = (int(g0.p[0]), 1, int(g0.q[0])), bool(g0.drift[0])
        fac = {"Naive": M.Naive, "Drift": M.Drift, "SMA(7)": lambda: M.SMA(7), "EMA": M.EMA,
               "Holt": M.Holt, "ARIMA (BIC)": arima_factory(o0, d0),
               "SMA*": (lambda w=tu["w"]: M.SMA(w)),
               "EMA*": (lambda a=tu["alpha"]: M.EMA(a)),
               "ARIMA*": arima_factory(tu["order"], tu["drift"]),
               "PolyLSM": M.PolyLSM, "Kalman alfa-beta": lambda: M.KalmanAB(2),
               "Kalman alfa-beta-gamma": lambda: M.KalmanAB(3)}
        res = E.rolling_origin(fac, y, TEST_ORIGINS)
        allres[c] = res
        tab = E.summarize(res, y)
        tabs[c] = tab
        print(f"\n--- {c} (за замовчуванням: SMA(7), EMA(α з SSE), ARIMA{o0} drift={d0}; "
              f"оптимізовані*: SMA({tu['w']}), EMA(α={tu['alpha']:.2f}), ARIMA{tu['order']} "
              f"drift={tu['drift']}) ---")
        for key in ("RMSE", "U2", "DA"):
            print(f"{key}:\n", tab.pivot(index="модель", columns="h", values=key)
                  .reindex(list(fac)).round(3 if key != "DA" else 2).to_string())
    P.plot_comparison(tabs, "fig5_comparison.png")

    # ------------------ 7b. Чутливість до режиму (зростання vs плато) ------------------
    header("7b. ЧУТЛИВІСТЬ ДО РЕЖИМУ: origins у фазі зростання (121..181) vs плато (241..303)")
    early = {}
    for c in cols:
        y = df[c].to_numpy()
        g0 = E.arima_grid(y[:OPT_ORIGINS[0]])
        o0, d0 = (int(g0.p[0]), 1, int(g0.q[0])), bool(g0.drift[0])
        fac = {"Naive": M.Naive, "Drift": M.Drift, "SMA(7)": lambda: M.SMA(7), "EMA": M.EMA,
               "Holt": M.Holt, "ARIMA (BIC)": arima_factory(o0, d0), "PolyLSM": M.PolyLSM,
               "Kalman alfa-beta": lambda: M.KalmanAB(2),
               "Kalman alfa-beta-gamma": lambda: M.KalmanAB(3)}
        early[c] = E.summarize(E.rolling_origin(fac, y, OPT_ORIGINS), y)
    models_e = list(next(iter(early.values()))["модель"].unique())
    rows = {}
    for mdl in models_e:
        rows[mdl] = {}
        for h in HORIZONS:
            rows[mdl][f"зростання h={h}"] = np.mean([early[c][(early[c]["модель"] == mdl) &
                                                     (early[c]["h"] == h)]["U2"].iloc[0] for c in cols])
            rows[mdl][f"плато h={h}"] = np.mean([tabs[c][(tabs[c]["модель"] == mdl) &
                                                   (tabs[c]["h"] == h)]["U2"].iloc[0] for c in cols])
    R_ = pd.DataFrame(rows).T
    order_cols = [f"{r} h={h}" for h in HORIZONS for r in ("зростання", "плато")]
    print("Середній Theil U2 за трьома рядами (менше 1 = краще за Naive):")
    print(R_[order_cols].round(2).to_string())

    # ------------------ 8. Підсумок та рекомендації -----------------------------------
    header("8. ПІДСУМОК: НАЙКРАЩИЙ МЕТОД ЗА ГОРИЗОНТОМ (середній Theil U2 за трьома рядами)")
    models = list(next(iter(tabs.values()))["модель"].unique())
    summ = {}
    for h in HORIZONS:
        u2 = {}
        for mdl in models:
            vals = []
            for c in cols:
                t = tabs[c]
                vals.append(t[(t["модель"] == mdl) & (t["h"] == h)]["U2"].iloc[0])
            u2[mdl] = np.mean(vals)
        summ[h] = u2
    S = pd.DataFrame(summ)
    S.columns = [f"h={h}" for h in HORIZONS]
    print(S.round(3).to_string())
    print()
    for j, h in enumerate(HORIZONS):
        best = S[f"h={h}"].idxmin()
        lag = int(np.ceil((h - 1) / 3))
        verdict = []
        for c in cols:
            if best == "Naive":
                continue
            stat, p = E.dm_test(allres[c][best]["err"][:, j], allres[c]["Naive"]["err"][:, j], lag)
            verdict.append(f"{c}: DM p={p:.3f}")
        print(f"h={h:>2}: найкращий {best} (U2={S[f'h={h}'].min():.3f}); "
              f"перевірка проти Naive: {'; '.join(verdict) if verdict else 'це Naive'}")
    print("\nГрупи методів (середній U2): ковзне вікно/згладжування (SMA, EMA, Holt), "
          "ARIMA, статистичне навчання (PolyLSM, Kalman).")
    groups = {"ковзне вікно / згладжування": [m_ for m_ in models if m_.startswith(("SMA", "EMA", "Holt"))],
              "ARIMA": [m_ for m_ in models if m_.startswith("ARIMA")],
              "статистичне навчання": [m_ for m_ in models if m_.startswith(("PolyLSM", "Kalman"))],
              "Naive / Drift": ["Naive", "Drift"]}
    G = pd.DataFrame({k: S.loc[v].min() for k, v in groups.items()}).T
    print("Найкращий U2 у групі:\n", G.round(3).to_string())
    print(f"\nЧас роботи: {time.time() - t0:.0f} с")
    plt.show()


if __name__ == "__main__":
    main()