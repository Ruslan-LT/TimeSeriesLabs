"""
Лабораторна робота №4. Пошук закономірностей в структурах Time Series.
Група вимог 1 (реальні дані з Лр1-3: курс USD, Ощадбанк: Купівля, Продаж, Нбу).

Модулі проєкту:
  ts_data.py       - завантаження та підготовка даних
  ts_analysis.py   - декомпозиція, властивості, кореляції, кластеризація, графіки
  ts_generator.py  - генерація синтетичних рядів та перевірка їх адекватності
  main.py          - запуск повного конвеєра

Залежності: numpy, pandas, scipy, matplotlib, statsmodels, openpyxl
    pip install numpy pandas scipy matplotlib statsmodels openpyxl
"""
import matplotlib.pyplot as plt
import pandas as pd

import ts_analysis as A
import ts_data as D
import ts_generator as G

REAL_FILE = "Oschadbank.xlsx"
PERIOD = 7          # період сезонності для STL (тиждень)
N_SIM = 200         # кількість синтетичних наборів для Монте-Карло
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)


def header(txt):
    print("\n" + "=" * 78 + f"\n{txt}\n" + "=" * 78)


def main():
    # ------------------------------ 1. Дані --------------------------------
    raw = D.load_usd(REAL_FILE)
    daily, filled = D.to_daily(raw)
    header("1. ДАНІ")
    print(f"Записів у файлі: {len(raw)}; календарних днів: {len(daily)}; "
          f"днів без запису (заповнено попереднім): {int(filled.sum())} "
          f"({filled.mean():.0%}); період {daily.index.min().date()} - {daily.index.max().date()}")
    print("Частка днів без запису за днем тижня (0=Пн ... 6=Нд):",
          filled.groupby(filled.index.dayofweek).mean().round(2).to_dict())

    # ---------------------------- 2. Декомпозиція --------------------------
    header(f"2. ДЕКОМПОЗИЦІЯ (STL, період {PERIOD} днів) ТА ВЛАСТИВОСТІ")
    dec = A.decompose(daily, PERIOD)
    props = A.properties(daily, dec)
    print(props.round(4).T.to_string())
    p_all, p_real = A.weekday_effect(daily, filled)
    print(f"\nВплив дня тижня на прирости (Kruskal-Wallis): усі дні p={p_all:.4f}; "
          f"лише реальні записи p={p_real:.4f}")

    # --------------------------- 3. Кореляції ------------------------------
    header("3. КОРЕЛЯЦІЙНИЙ АНАЛІЗ")
    corr = A.correlation_analysis(daily)
    print("Pearson, рівні:\n", corr["pearson_levels"].round(3))
    print("\nPearson, прирости:\n", corr["pearson_returns"].round(3))
    print("\nSpearman, прирости:\n", corr["spearman_returns"].round(3))
    for pair, s in corr["ccf"].items():
        top = s.drop(0).abs().idxmax()
        print(f"CCF {pair}: lag0={s[0]:.2f}; найбільша за модулем при lag≠0: "
              f"lag={top} (r={s[top]:.2f})")
    print("\nТест Грейнджера (мін. p за лагами 1..5, на приростах):")
    for k, v in corr["granger"].items():
        print(f"  {k:20} p = {v:.4g}  -> {'є причинний зв’язок' if v < 0.05 else 'немає'}")

    # --------------------------- 4. Кластеризація --------------------------
    header("4. КЛАСТЕРИЗАЦІЯ")
    link, names, ccorr = A.cluster_series(daily)
    print("Кореляції приростів (рівень кластеризації рядів):\n", ccorr.round(2))
    shapes = A.cluster_shapes(daily)
    k, centers, lab = shapes[3]
    print(f"\nКласична кластеризація (форма вікон 30 днів): k={k}; силует за k: "
          f"{ {a: round(b, 3) for a, b in shapes[4].items()} }; "
          f"розміри: {pd.Series(lab).value_counts().sort_index().to_dict()}")
    multi = A.cluster_multifactor(daily)
    k2, _, lab2 = multi[3]
    F = multi[1].assign(кластер=lab2)
    print(f"\nБагатофакторна кластеризація: k={k2}; силует за k: "
          f"{ {a: round(b, 3) for a, b in multi[4].items()} }")
    print(F.groupby("кластер").mean().round(3).T.to_string())
    print("Розміри кластерів:", F["кластер"].value_counts().sort_index().to_dict())

    # --------------------------- 5. Візуалізація ---------------------------
    A.plot_decomposition(daily, dec, "fig4_decomposition.png")
    A.plot_properties(daily, "fig4_properties.png")
    A.plot_correlation(daily, corr, "fig4_correlation.png")
    A.plot_clusters(daily, link, names, shapes, multi,
                    "fig4_cluster_series.png", "fig4_cluster_windows.png")

    # --------------------------- 6. Генерація ------------------------------
    header("5. ГЕНЕРАЦІЯ СИНТЕТИЧНИХ РЯДІВ ТА ПЕРЕВІРКА АДЕКВАТНОСТІ")
    model = G.UsdSynthesizer().fit(daily, filled)
    print("Параметри моделі: степінь тренду", model.deg, "| AR(1) phi",
          {c: round(float(v), 3) for c, v in zip(model.cols, model.phi)}, "| крок котирування", model.tick)
    print("Ймовірність дня без запису за днем тижня:", model.p_fill.round(2).tolist())
    tab, ks, sims = G.adequacy(daily, model, n_sim=N_SIM)
    print(f"\nПорівняння показників (Монте-Карло, {N_SIM} синтетичних наборів):")
    print(tab.round(4).to_string())
    print(f"\nЧастка показників у 95% інтервалі синтетичних: {tab['адекватно'].mean():.0%}")
    print("KS-тест розподілу приростів (реальні vs синтетичні), p-value:",
          {c: round(float(v), 3) for c, v in ks.items()})
    G.plot_adequacy(daily, sims, "fig4_synthetic.png")
    plt.show()


if __name__ == "__main__":
    main()