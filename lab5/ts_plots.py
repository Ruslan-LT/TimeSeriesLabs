"""Візуалізація для Лр5."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

import ts_models as M

COL = {"Naive": "gray", "Drift": "tab:brown", "SMA": "tab:cyan", "EMA": "tab:olive",
       "Holt": "tab:purple", "ARIMA": "tab:red", "PolyLSM": "tab:green",
       "Kalman alfa-beta": "tab:blue", "Kalman alfa-beta-gamma": "tab:pink"}


def _c(name):
    for k, v in COL.items():
        if name.startswith(k):
            return v
    return "k"


def plot_smoothing(df, path):
    fig, ax = plt.subplots(len(df.columns), 1, figsize=(12, 3.8 * len(df.columns)))
    for a, c in zip(np.atleast_1d(ax), df.columns):
        s = df[c]
        a.plot(s, color="lightgray", lw=1.5, label=c)
        a.plot(s.rolling(7).mean(), label="SMA(7)", lw=1.3)
        a.plot(s.rolling(30).mean(), label="SMA(30)", lw=1.5)
        a.plot(s.ewm(alpha=0.3).mean(), label="EMA(α=0,3)", lw=1.3, ls="--")
        a.set_title(f"Згладжування ковзним вікном: {c} (більше вікно = гладше, але більше запізнення)")
        a.legend(ncol=4, fontsize=8)
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)


def plot_arima_diag(y, order, drift, path, name="Купівля"):
    m = M.ARIMAModel(order, drift).fit(y)
    resid = np.asarray(m.res.resid)[1:]
    fig, ax = plt.subplots(2, 3, figsize=(16, 8))
    d = np.diff(y)
    plot_acf(d, lags=30, ax=ax[0, 0], title=f"ACF різниць {name}")
    plot_pacf(d, lags=30, ax=ax[0, 1], title="PACF різниць", method="ywm")
    ax[0, 2].plot(y, lw=0.9, label="ряд")
    ax[0, 2].plot(np.asarray(m.res.fittedvalues), lw=0.9, label="ARIMA (в-вибірці)")
    ax[0, 2].set_title(f"{m.name}: підгонка")
    ax[0, 2].legend()
    ax[1, 0].plot(resid, lw=0.8)
    ax[1, 0].axhline(0, color="k", lw=0.6)
    ax[1, 0].set_title("Залишки моделі")
    plot_acf(resid, lags=30, ax=ax[1, 1], title="ACF залишків")
    stats.probplot(resid, plot=ax[1, 2])
    ax[1, 2].set_title("QQ-графік залишків")
    for a in ax.ravel():
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)


def plot_backtest(df, paths_by_col, n_tr, path):
    cols = list(df.columns)
    fig, ax = plt.subplots(len(cols), 1, figsize=(13, 4.8 * len(cols)))
    for a, c in zip(np.atleast_1d(ax), cols):
        y = df[c].to_numpy()
        a.plot(np.arange(len(y)), y, "k", lw=1.6, label="факт")
        for name, (fc, iv) in paths_by_col[c].items():
            if name.startswith("Kalman alfa-beta-gamma"):
                continue                                   # вибухає (див. таблицю)
            a.plot(np.arange(n_tr, n_tr + len(fc)), fc, lw=1.4, color=_c(name), label=name)
            if iv is not None:
                a.fill_between(np.arange(n_tr, n_tr + len(fc)), iv[0], iv[1], color=_c(name),
                               alpha=0.12)
        a.axvline(n_tr, color="k", ls=":")
        for f in (0.5, 1.0, 1.5, 2.0):
            a.axvline(n_tr + int(f * n_tr), color="gray", ls=":", lw=0.7)
        a.set_ylim(y.min() - 1, y.max() + 2.5)
        a.set_title(f"Backtest {c}: навчання на 1/3, прогноз на 0.5·, 1·, 1.5·, 2× довжини навчальної вибірки")
        a.legend(ncol=4, fontsize=8)
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)


def plot_extrapolation(df, fc_by_col, path, mult=(0.5, 1.0, 1.5, 2.0)):
    cols = list(df.columns)
    n = len(df)
    fig, ax = plt.subplots(len(cols), 1, figsize=(13, 4.8 * len(cols)))
    for a, c in zip(np.atleast_1d(ax), cols):
        a.plot(np.arange(n), df[c].to_numpy(), "k", lw=1.5, label="факт")
        for name, (fc, iv) in fc_by_col[c].items():
            a.plot(np.arange(n, n + len(fc)), fc, lw=1.4, color=_c(name), label=name)
            if iv is not None:
                a.fill_between(np.arange(n, n + len(fc)), iv[0], iv[1], color=_c(name), alpha=0.12)
        for f in mult:
            a.axvline(n + int(f * n), color="gray", ls=":", lw=0.8)
        a.set_ylim(df[c].min() - 1, df[c].max() + 12)
        a.set_title(f"Екстраполяція {c} на 0.5, 1.0, 1.5, 2.0 інтервалу спостереження (n={n}); сірий пунктир - межі")
        a.legend(ncol=4, fontsize=8)
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)


def plot_optimization(curves, arima_grids, path):
    cols = list(curves)
    fig, ax = plt.subplots(len(cols), 3, figsize=(17, 4 * len(cols)))
    for i, c in enumerate(cols):
        w, cw, a_, ca = curves[c]
        ax[i, 0].plot(list(cw), list(cw.values()), marker=".")
        ax[i, 0].axvline(w, color="r", ls="--", label=f"оптимум w={w}")
        ax[i, 0].set_title(f"{c}: SMA, CV-RMSE vs вікно")
        ax[i, 0].legend()
        ax[i, 1].semilogx(list(ca), list(ca.values()), marker=".")
        ax[i, 1].axvline(a_, color="r", ls="--", label=f"оптимум α={a_:.2f}")
        ax[i, 1].set_title(f"{c}: EMA, CV-RMSE vs α")
        ax[i, 1].legend()
        g = arima_grids[c]
        g = g[g.drift == g.sort_values("BIC").iloc[0].drift]
        piv = g.pivot(index="p", columns="q", values="BIC")
        im = ax[i, 2].imshow(piv.to_numpy(), cmap="viridis_r")
        ax[i, 2].set_xticks(range(len(piv.columns)), piv.columns)
        ax[i, 2].set_yticks(range(len(piv.index)), piv.index)
        for r in range(piv.shape[0]):
            for q in range(piv.shape[1]):
                ax[i, 2].text(q, r, f"{piv.iloc[r, q]:.0f}", ha="center", va="center",
                              color="w", fontsize=8)
        ax[i, 2].set_title(f"{c}: BIC ARIMA(p,1,q)")
        ax[i, 2].set_xlabel("q")
        ax[i, 2].set_ylabel("p")
        for k in (0, 1):
            ax[i, k].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)


def plot_comparison(tabs, path):
    cols = list(tabs)
    fig, ax = plt.subplots(1, len(cols), figsize=(6 * len(cols), 5), sharey=True)
    for a, c in zip(np.atleast_1d(ax), cols):
        t = tabs[c]
        for name in t["модель"].unique():
            s = t[t["модель"] == name]
            a.plot(s["h"], s["U2"], marker="o", label=name, color=_c(name),
                   lw=2.2 if name.endswith("*") else 1.2)
        a.axhline(1, color="k", lw=0.8)
        a.set_yscale("log")
        a.set_xscale("log")
        a.set_xticks(list(t["h"].unique()), [str(h) for h in t["h"].unique()])
        a.set_title(f"{c}: Theil U2 (менше 1 = краще за Naive)")
        a.set_xlabel("горизонт, днів")
        a.grid(alpha=0.3)
    np.atleast_1d(ax)[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=140)