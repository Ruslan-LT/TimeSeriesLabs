"""Модуль поглибленого аналізу реальних Time Series:
декомпозиція, властивості, кореляційний аналіз, кластеризація, візуалізація."""
import contextlib
import io
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist, squareform
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, grangercausalitytests, kpss

SEED = 42


# ============================ Допоміжні показники ===========================
def log_returns(df):
    return np.log(df).diff().dropna()


def hurst(x, taus=range(2, 21)):
    """Показник Херста за масштабуванням приростів: std(x[t+tau]-x[t]) ~ tau^H.
    H=0.5 - випадкове блукання, H>0.5 - персистентність (тренд), H<0.5 - повернення до середнього."""
    x = np.asarray(x, float)
    sd = [np.std(x[t:] - x[:-t]) for t in taus]
    return float(np.polyfit(np.log(list(taus)), np.log(sd), 1)[0])


def strengths(res):
    """Сила тренду та сезонності за STL (Hyndman): 1 - Var(R)/Var(T+R), 1 - Var(R)/Var(S+R)."""
    r = res.resid
    ft = max(0.0, 1 - np.var(r) / np.var(res.trend + r))
    fs = max(0.0, 1 - np.var(r) / np.var(res.seasonal + r))
    return float(ft), float(fs)


# ============================== Декомпозиція ================================
def decompose(df, period=7):
    """STL (робастна) для кожного ряду. Повертає {назва: результат}."""
    return {c: STL(df[c], period=period, robust=True).fit() for c in df.columns}


# ============================== Властивості =================================
def properties(df, decomps):
    rows = {}
    ret = log_returns(df)
    for c in df.columns:
        x, r, res = df[c], ret[c], decomps[c]
        ft, fs = strengths(res)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kp = kpss(x, regression="ct", nlags="auto")[1]
            adf_l = adfuller(x, autolag="AIC")[1]
            adf_d = adfuller(x.diff().dropna(), autolag="AIC")[1]
        lb = acorr_ljungbox(res.resid, lags=[10])["lb_pvalue"].iloc[0]
        rows[c] = {
            "mean": x.mean(), "std": x.std(), "min": x.min(), "max": x.max(),
            "ADF p (рівні)": adf_l,
            "ADF p (різниці)": adf_d,
            "KPSS p (рівні, тренд)": kp,
            "Hurst H": hurst(x.to_numpy()),
            "сила тренду Ft": ft, "сила сезонності Fs": fs,
            "ret std, %": r.std() * 100, "ret skew": stats.skew(r),
            "ret ex.kurt": stats.kurtosis(r),
            "частка нульових приростів": float((r.abs() < 1e-12).mean()),
            "ACF ret lag1": float(r.autocorr(1)), "ACF ret lag7": float(r.autocorr(7)),
            "Jarque-Bera p (ret)": stats.jarque_bera(r)[1],
            "Ljung-Box p (залишки STL)": lb,
        }
    return pd.DataFrame(rows)


def weekday_effect(df, filled):
    """Чи залежать прирости від дня тижня (Kruskal-Wallis) - окремо для всіх днів
    і лише для днів, у яких курс реально публікувався."""
    r = log_returns(df).iloc[:, 0]
    wd = r.index.dayofweek
    all_p = stats.kruskal(*[r[wd == d] for d in range(7)])[1]
    real = r[~filled.reindex(r.index)]
    wd2 = real.index.dayofweek
    groups = [real[wd2 == d] for d in range(7) if (wd2 == d).sum() > 3]
    real_p = stats.kruskal(*groups)[1]
    return all_p, real_p


# ============================ Кореляційний аналіз ===========================
def ccf(a, b, maxlag=10):
    """corr(a[t], b[t+lag]) для lag=-maxlag..maxlag (lag>0: b запізнюється за a)."""
    a, b = np.asarray(a), np.asarray(b)
    out = {}
    for lag in range(-maxlag, maxlag + 1):
        if lag >= 0:
            out[lag] = np.corrcoef(a[:len(a) - lag], b[lag:])[0, 1]
        else:
            out[lag] = np.corrcoef(a[-lag:], b[:len(b) + lag])[0, 1]
    return pd.Series(out)


def correlation_analysis(df):
    ret = log_returns(df)
    res = {
        "pearson_levels": df.corr(),
        "pearson_returns": ret.corr(),
        "spearman_returns": ret.corr(method="spearman"),
        "ccf": {}, "granger": {},
    }
    cols = list(df.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            res["ccf"][(cols[i], cols[j])] = ccf(ret[cols[i]], ret[cols[j]])
    pairs = [("Нбу", "Купівля"), ("Купівля", "Нбу"), ("Нбу", "Продаж"), ("Продаж", "Нбу")]
    for cause, effect in pairs:
        if cause in cols and effect in cols:
            with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                warnings.simplefilter("ignore")
                g = grangercausalitytests(ret[[effect, cause]], maxlag=5)
            res["granger"][f"{cause} -> {effect}"] = min(g[l][0]["ssr_ftest"][1]
                                                       for l in g)
    return res


# ============================== Кластеризація ===============================
def silhouette(X, labels):
    D = cdist(X, X)
    s = []
    for i in range(len(X)):
        same = labels == labels[i]
        if same.sum() < 2:
            s.append(0.0)
            continue
        a = D[i, same].sum() / (same.sum() - 1)
        b = min(D[i, labels == k].mean() for k in set(labels) if k != labels[i])
        s.append((b - a) / max(a, b))
    return float(np.mean(s))


def kmeans_best(X, kmin=2, kmax=6, tol=0.05):
    """k-means (k-means++). k обирається за силуетом з принципом ощадливості:
    найменше k, силует якого не гірший за (1 - tol) від максимального."""
    runs, scores = {}, {}
    for k in range(kmin, kmax + 1):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            centers, labels = kmeans2(X, k, minit="++", seed=SEED, iter=100)
        if len(set(labels)) < k:
            continue
        runs[k] = (k, centers, labels)
        scores[k] = silhouette(X, labels)
    top = max(scores.values())
    k_best = min(k for k, v in scores.items() if v >= (1 - tol) * top)
    return runs[k_best], scores


def windows(x, L, step):
    x = np.asarray(x, float)
    idx = np.arange(0, len(x) - L + 1, step)
    return idx, np.array([x[i:i + L] for i in idx])


def cluster_series(df):
    """Кластеризація самих рядів (ієрархічна, відстань = 1 - кореляція приростів).
    До рядів додається похідний ряд 'Спред' = Продаж - Купівля."""
    d = df.copy()
    d["Спред"] = d["Продаж"] - d["Купівля"]
    corr = log_returns(df).join(d["Спред"].diff().dropna()).corr()
    dist = squareform(1 - corr.to_numpy(), checks=False)
    return linkage(np.clip(dist, 0, None), "average"), list(corr.columns), corr


def cluster_shapes(df, col="Купівля", L=30, step=3):
    """Класична кластеризація за формою: z-нормовані вікна довжини L."""
    idx, W = windows(df[col], L, step)
    Z = (W - W.mean(1, keepdims=True)) / np.where(W.std(1, keepdims=True) == 0, 1,
                                                   W.std(1, keepdims=True))
    best, scores = kmeans_best(Z)
    return idx, W, Z, best, scores


def cluster_multifactor(df, L=30, step=3):
    """Багатофакторна кластеризація вікон: ознаки з усіх рядів одразу
    (відносний нахил, волатильність приростів кожного ряду, середній спред
    та положення Нбу всередині спреду)."""
    ret = log_returns(df).reindex(df.index).fillna(0)
    spread = df["Продаж"] - df["Купівля"]
    pos = (df["Нбу"] - df["Купівля"]) / spread
    feats, idx = [], np.arange(0, len(df) - L + 1, step)
    tt = np.arange(L)
    for i in idx:
        row = []
        for c in df.columns:
            seg = df[c].iloc[i:i + L].to_numpy()
            row += [np.polyfit(tt, seg, 1)[0] / seg.mean() * 100,   # %/день
                    ret[c].iloc[i:i + L].std() * 100]
        row += [spread.iloc[i:i + L].mean(), pos.iloc[i:i + L].mean()]
        feats.append(row)
    names = [f"{c}: {k}" for c in df.columns for k in ("нахил %/д", "волат. %")] + \
            ["спред", "позиція Нбу"]
    F = pd.DataFrame(feats, columns=names)
    Z = ((F - F.mean()) / F.std().replace(0, 1)).to_numpy()
    best, scores = kmeans_best(Z)
    return idx, F, Z, best, scores


# ============================== Візуалізація ================================
def plot_decomposition(df, decomps, path):
    cols = list(df.columns)
    fig, ax = plt.subplots(4, len(cols), figsize=(5 * len(cols), 9), sharex=True)
    for j, c in enumerate(cols):
        r = decomps[c]
        for i, (comp, name) in enumerate(((df[c], "ряд"), (r.trend, "тренд"),
                                          (r.seasonal, "сезонність (7 днів)"),
                                          (r.resid, "залишок"))):
            ax[i, j].plot(comp.index, comp.to_numpy(), lw=0.9)
            ax[i, j].grid(alpha=0.3)
            if j == 0:
                ax[i, j].set_ylabel(name)
        ax[0, j].set_title(c)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=140)


def plot_properties(df, path, col="Купівля"):
    x, r = df[col], log_returns(df)[col]
    fig, ax = plt.subplots(2, 3, figsize=(16, 8))
    ax[0, 0].plot(x, lw=0.8, label=col)
    ax[0, 0].plot(x.rolling(30).mean(), "r", label="ковзне середнє (30)")
    ax2 = ax[0, 0].twinx()
    ax2.plot(x.rolling(30).std(), "g--", lw=1)
    ax2.set_ylabel("ковзне std (30), зелений")
    ax[0, 0].legend(fontsize=8)
    ax[0, 0].set_title(f"{col}: рівень і волатильність")
    ax[0, 1].hist(r, bins=40, density=True, alpha=0.6, edgecolor="k")
    xs = np.linspace(r.min(), r.max(), 300)
    ax[0, 1].plot(xs, stats.norm.pdf(xs, r.mean(), r.std()), "r")
    ax[0, 1].set_title("Прирости (log): гістограма vs нормальний закон")
    stats.probplot(r, plot=ax[0, 2])
    ax[0, 2].set_title("QQ-графік приростів")
    plot_acf(r, lags=30, ax=ax[1, 0], title="ACF приростів")
    plot_pacf(r, lags=30, ax=ax[1, 1], title="PACF приростів", method="ywm")
    f, p = (np.fft.rfftfreq(len(r), 1), np.abs(np.fft.rfft(r - r.mean())) ** 2)
    ax[1, 2].plot(f[1:], p[1:])
    ax[1, 2].axvline(1 / 7, color="r", ls="--", label="період 7 днів")
    ax[1, 2].set_title("Періодограма приростів")
    ax[1, 2].set_xlabel("частота, 1/день")
    ax[1, 2].legend()
    for a in ax.ravel():
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)


def plot_correlation(df, corr, path):
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    for a, key, title in ((ax[0], "pearson_levels", "Pearson, рівні (хибна кореляція)"),
                          (ax[1], "pearson_returns", "Pearson, прирости")):
        m = corr[key]
        im = a.imshow(m, vmin=-1, vmax=1, cmap="RdBu_r")
        a.set_xticks(range(len(m)), m.columns, rotation=30)
        a.set_yticks(range(len(m)), m.index)
        for i in range(len(m)):
            for j in range(len(m)):
                a.text(j, i, f"{m.iloc[i, j]:.2f}", ha="center", va="center")
        a.set_title(title)
    fig.colorbar(im, ax=ax[:2], shrink=0.8)
    for pair, s in corr["ccf"].items():
        ax[2].plot(s.index, s.to_numpy(), marker="o", ms=3, label=" / ".join(pair))
    ax[2].axhline(0, color="k", lw=0.6)
    ax[2].set_title("Крос-кореляція приростів (lag>0: другий запізнюється)")
    ax[2].set_xlabel("lag, днів")
    ax[2].legend(fontsize=8)
    ax[2].grid(alpha=0.3)
    fig.savefig(path, dpi=140, bbox_inches="tight")


def plot_clusters(df, link, names, shapes, multi, path_series, path_windows, L=30):
    fig, ax = plt.subplots(figsize=(6, 4))
    dendrogram(link, labels=names, ax=ax)
    ax.set_title("Кластеризація рядів (1 - кореляція приростів)")
    fig.tight_layout()
    fig.savefig(path_series, dpi=140)

    idx, W, Z, (k, centers, lab), _ = shapes
    idx2, F, Zm, (k2, c2, lab2), _ = multi
    fig, ax = plt.subplots(3, 1, figsize=(13, 11))
    cmap = plt.get_cmap("tab10")
    for c in range(k):
        ax[0].plot(centers[c], color=cmap(c), lw=2, label=f"форма {c} (n={int((lab==c).sum())})")
    ax[0].set_title(f"Центроїди кластерів форми (z-нормовані вікна {L} днів), k={k}")
    ax[0].legend(fontsize=8)
    for a, ids, labels, kk, title in ((ax[1], idx, lab, k, "Кластери форми"),
                                      (ax[2], idx2, lab2, k2, "Багатофакторні кластери")):
        a.plot(df.index, df["Купівля"].to_numpy(), color="gray", lw=0.8)
        for c in range(kk):
            sel = ids[labels == c]
            a.scatter(df.index[sel + L // 2], df["Купівля"].to_numpy()[sel + L // 2],
                      s=14, color=cmap(c), label=f"кластер {c}")
        a.set_title(f"{title}, k={kk} (кольором позначено центр вікна)")
        a.legend(fontsize=8, ncol=kk)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path_windows, dpi=140)