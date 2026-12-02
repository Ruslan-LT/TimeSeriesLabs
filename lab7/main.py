"""ЛР7 (рівень II): прогноз курсу «Продаж» Ощадбанку двома нейромережами: LSTM та 1D-CNN."""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from ts_data import load_series, analyze, prepare
from ts_models import build_lstm, build_cnn, train, predict_one_step, recursive_forecast, draw_architecture
from ts_eval import metrics

# ---------- параметри ----------
DATA_FILE = "Oschadbank.xlsx"
TARGET = "sell"          # buy / sell / nbu
LOOKBACK = 30            # довжина вікна (днів)
TRAIN, VAL = 0.70, 0.15  # решта (15 %) = тест
FUTURE_DAYS = 30         # прогноз за межі інтервалу спостереження
SEED = 42
OUT = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})


def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(OUT, name), bbox_inches="tight"); plt.close(fig)


def main():
    tf.keras.utils.set_random_seed(SEED)
    series = load_series(os.path.join(OUT, DATA_FILE), TARGET)
    print(f"Ряд: {series.index[0].date()} .. {series.index[-1].date()}, n={len(series)}")

    # 1. Дослідження властивостей та декомпозиція
    stats, dec = analyze(series, period=7)
    print(f"ADF: stat={stats['adf_stat']:.3f}, p={stats['adf_p']:.3f} "
          f"({'стаціонарний' if stats['adf_p'] < 0.05 else 'НЕстаціонарний'})")
    fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
    for ax, (t, s) in zip(axes, [("Ряд", dec.observed), ("Тренд", dec.trend),
                                 ("Сезонність (7 днів)", dec.seasonal), ("Залишок", dec.resid)]):
        ax.plot(s); ax.set_title(t)
    save(fig, "fig7_decomposition.png")

    # 2. Препроцесінг
    d = prepare(series, LOOKBACK, TRAIN, VAL)
    sc = d["scaler"]
    inv = lambda a: sc.inverse_transform(np.asarray(a).reshape(-1, 1)).ravel()
    dates = series.index
    y_te = inv(d["y_te"]); dates_te = dates[d["idx_te"]]
    print(f"train/val/test вікон: {len(d['y_tr'])}/{len(d['y_va'])}/{len(d['y_te'])}")

    # 3. Моделі
    nets = {"LSTM": build_lstm(LOOKBACK), "CNN1D": build_cnn(LOOKBACK)}
    rows, hist, p_one, p_rec, p_fut = [], {}, {}, {}, {}
    n_te = len(d["y_te"])

    # базова модель «наївний прогноз» (значення вчора)
    naive = inv(d["X_te"][:, -1, 0])
    rows.append({"Модель": "Naive", "Режим": "1 крок", **metrics(y_te, naive)})

    for name, model in nets.items():
        draw_architecture(model, os.path.join(OUT, f"fig7_arch_{name}.png"))
        hist[name] = train(model, d)
        print(f"{name}: епох {len(hist[name].history['loss'])}, params={model.count_params()}")

        # а) прогноз «на ділянці спостереження»: 1 крок на тесті
        p_one[name] = inv(predict_one_step(model, d["X_te"]))
        rows.append({"Модель": name, "Режим": "1 крок", **metrics(y_te, p_one[name])})
        # б) рекурсивний прогноз на всю тестову ділянку (без доступу до істини)
        p_rec[name] = inv(recursive_forecast(model, d["scaled"][:d["i_va"]], LOOKBACK, n_te))
        rows.append({"Модель": name, "Режим": "рекурсивний", **metrics(y_te, p_rec[name])})
        # в) прогноз за межі інтервалу спостереження
        p_fut[name] = inv(recursive_forecast(model, d["scaled"], LOOKBACK, FUTURE_DAYS))

    # 4. Таблиця та графіки
    table = pd.DataFrame(rows).round(4)
    print("\n", table.to_string(index=False))
    table.to_csv(os.path.join(OUT, "results7.csv"), index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, name in zip(axes, nets):
        h = hist[name].history
        ax.plot(h["loss"], label="train"); ax.plot(h["val_loss"], label="val")
        ax.set_title(f"{name}: функція втрат (Huber)"); ax.set_xlabel("епоха"); ax.legend()
    save(fig, "fig7_loss.png")

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(dates[-120:], series.values[-120:], "k", label="факт")
    ax.plot(dates_te, naive, ":", color="gray", label="Naive")
    for name in nets: ax.plot(dates_te, p_one[name], label=name)
    ax.axvline(dates[d["i_va"]], color="r", ls="--", label="початок тесту")
    ax.set_title("Тест: прогноз на 1 крок"); ax.legend(); save(fig, "fig7_test_onestep.png")

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(dates[-120:], series.values[-120:], "k", label="факт")
    for name in nets: ax.plot(dates_te, p_rec[name], label=f"{name} (рекурсивний)")
    ax.axvline(dates[d["i_va"]], color="r", ls="--", label="початок тесту")
    ax.set_title("Тест: рекурсивний прогноз на всю тестову ділянку"); ax.legend()
    save(fig, "fig7_test_recursive.png")

    fut_dates = pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=FUTURE_DAYS)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(dates[-90:], series.values[-90:], "k", label="факт")
    for name in nets: ax.plot(fut_dates, p_fut[name], label=f"{name}")
    ax.axvline(dates[-1], color="r", ls="--", label="кінець спостереження")
    ax.set_title(f"Прогноз за межі інтервалу ({FUTURE_DAYS} днів)"); ax.legend()
    save(fig, "fig7_future.png")

    one = table[table["Режим"] == "1 крок"].set_index("Модель")
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5))
    for ax, m in zip(axes, ["MAE", "RMSE", "MAPE, %", "R2"]):
        one[m].plot.bar(ax=ax, color=["gray", "tab:blue", "tab:orange"]); ax.set_title(m)
        ax.tick_params(axis="x", rotation=0)
    fig.suptitle("Індикатори якості (тест, 1 крок)"); save(fig, "fig7_metrics.png")
    print("Готово. Графіки: fig7_*.png, таблиця: results7.csv")


if __name__ == "__main__":
    main()
