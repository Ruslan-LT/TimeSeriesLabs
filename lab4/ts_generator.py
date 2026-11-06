"""Модуль генерації синтетичних (модельних) Time Series із виявленими
закономірностями та перевірки їх адекватності реальним даним.

Модель (для кожного ряду курсу):
  приріст d[t] = m[t] + e[t],  e[t] = phi * e[t-1] + u[t]
  m[t]  - детермінований дрейф (різниця МНК-полінома, степінь обирається
          часовою крос-валідацією);
  e[t]  - AR(1)-складова (виявлена ACF приростів lag1 > 0);
  u[t]  - інновації: bootstrap РЯДКІВ матриці інновацій усіх рядів одразу
          (зберігає важкі хвости та міжрядову кореляцію);
  рівень = x0 + cumsum(d); округлення до кроку котирування (0.05 грн для
  Купівлі/Продажу). Календарна маска: у "дні без запису" (ймовірність за днем
  тижня оцінена з реальних даних) ринок не рухається (прирісту немає),
  і діє попереднє значення.
"""
import numpy as np
import pandas as pd
from scipy import stats

import ts_analysis as A


# ----------------------------- Допоміжне -------------------------------------
def poly_trend(y, deg):
    t = np.linspace(-1, 1, len(y))
    return np.polyval(np.polyfit(t, y, deg), t)


def choose_degree(y, max_deg=4, origins=(0.5, 0.6, 0.7, 0.8), h_frac=0.2):
    """Степінь тренду за часовою крос-валідацією (як у Лр2): помилка прогнозу
    на відрізку, якого модель не бачила."""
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


def detect_tick(x, share=0.9):
    """Крок котирування: найкрупніший крок із {0.1, 0.05, 0.01}, на сітці якого
    лежить не менше 90% значень ряду (None - неперервний ряд)."""
    for tick in (0.1, 0.05, 0.01):
        if np.mean(np.isclose(np.round(x / tick) * tick, x, atol=1e-6)) >= share:
            return tick
    return None


class UsdSynthesizer:
    def fit(self, daily, filled):
        self.cols = list(daily.columns)
        self.index = daily.index
        n, k = len(daily), len(self.cols)
        obs = ~filled.to_numpy()
        X = daily.to_numpy()
        self.x0 = X[0].copy()
        self.deg, self.tick = {}, {}
        self.drift, self.phi = np.zeros((n, k)), np.zeros(k)
        d = np.diff(X, axis=0, prepend=np.nan)
        # дрейф на "робочий" день: загальний приріст тренду / частка робочих днів
        scale = n / obs.sum()
        for j, c in enumerate(self.cols):
            self.deg[c] = choose_degree(X[:, j])
            trend = poly_trend(X[:, j], self.deg[c])
            self.drift[1:, j] = np.diff(trend) * scale
            self.tick[c] = detect_tick(X[:, j][obs])
        # "чисті" прирости: дні, коли t, t-1 і t-2 були реальними записами
        ok2 = np.zeros(n, bool)
        ok2[2:] = obs[2:] & obs[1:-1] & obs[:-2]
        e = d - self.drift
        for j in range(k):
            self.phi[j] = self._ar1(e[:, j], ok2)
        u = np.full((n, k), np.nan)
        u[2:] = e[2:] - self.phi * e[1:-1]
        U = u[ok2]
        self.U = U - U.mean(axis=0)                        # центруємо: дрейф задає тренд
        self.p_fill = (filled.groupby(filled.index.dayofweek).mean()
                       .reindex(range(7), fill_value=0).to_numpy())
        return self

    @staticmethod
    def _ar1(e, ok2):
        idx = np.where(ok2)[0]
        a, b = e[idx - 1], e[idx]
        return float(np.sum(a * b) / np.sum(a * a))

    def simulate(self, rng):
        n, k = len(self.index), len(self.cols)
        filled = rng.random(n) < self.p_fill[self.index.dayofweek]
        filled[0] = False
        U = self.U[rng.integers(0, len(self.U), size=n)]
        X = np.zeros((n, k))
        X[0] = self.x0
        e = np.zeros(k)
        for t in range(1, n):
            if filled[t]:
                X[t] = X[t - 1]                              # ринок не рухається
                continue
            e = self.phi * e + U[t]
            X[t] = X[t - 1] + self.drift[t] + e
        for j, c in enumerate(self.cols):
            if self.tick[c]:
                X[:, j] = np.round(X[:, j] / self.tick[c]) * self.tick[c]
        return pd.DataFrame(X, index=self.index, columns=self.cols)


# ------------------------- Показники для порівняння --------------------------
def indicators(df, period=7):
    """Вектор показників (за кожним рядом + кореляції приростів)."""
    ret = A.log_returns(df)
    out = {}
    for c in df.columns:
        r = ret[c]
        res = A.STL(df[c], period=period, robust=True).fit()
        ft, _ = A.strengths(res)
        out[f"{c}: mean"] = df[c].mean()
        out[f"{c}: std"] = df[c].std()
        out[f"{c}: ret std %"] = r.std() * 100
        out[f"{c}: ret ex.kurt"] = stats.kurtosis(r)
        out[f"{c}: нульові прирости"] = float((r.abs() < 1e-12).mean())
        out[f"{c}: ACF ret lag1"] = float(r.autocorr(1))
        out[f"{c}: Hurst H"] = A.hurst(df[c].to_numpy())
        out[f"{c}: сила тренду Ft"] = ft
    cols = list(df.columns)
    cm = ret.corr()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            out[f"corr ret {cols[i]}/{cols[j]}"] = cm.iloc[i, j]
    return pd.Series(out)


def adequacy(real, model, n_sim=200, seed=1):
    """Монте-Карло: n_sim синтетичних наборів. Показник адекватний, якщо реальне
    значення потрапляє в 95% інтервал [2.5%, 97.5%] розподілу синтетичних."""
    rng = np.random.default_rng(seed)
    sims = [model.simulate(rng) for _ in range(n_sim)]
    I_real = indicators(real)
    I_sim = pd.DataFrame([indicators(s) for s in sims])
    tab = pd.DataFrame({
        "реальні": I_real,
        "синт. (середнє)": I_sim.mean(),
        "2.5%": I_sim.quantile(0.025),
        "97.5%": I_sim.quantile(0.975),
    })
    tab["адекватно"] = (tab["реальні"] >= tab["2.5%"]) & (tab["реальні"] <= tab["97.5%"])
    pooled = pd.concat([A.log_returns(s) for s in sims])
    rr = A.log_returns(real)
    ks = {c: stats.ks_2samp(rr[c], pooled[c])[1] for c in real.columns}
    return tab, ks, sims


# ------------------------------ Візуалізація ---------------------------------
def plot_adequacy(real, sims, path, n_show=6):
    import matplotlib.pyplot as plt
    from statsmodels.tsa.stattools import acf
    cols = list(real.columns)
    fig, ax = plt.subplots(3, len(cols), figsize=(5.2 * len(cols), 11))
    rr = A.log_returns(real)
    for j, c in enumerate(cols):
        for s in sims[:n_show]:
            ax[0, j].plot(s.index, s[c].to_numpy(), color="tab:orange", lw=0.7, alpha=0.7)
        ax[0, j].plot(real.index, real[c].to_numpy(), "k", lw=1.6, label="реальні")
        ax[0, j].plot([], [], color="tab:orange", label=f"синтетичні ({n_show} з {len(sims)})")
        ax[0, j].set_title(c)
        ax[0, j].legend(fontsize=8)
        pooled = pd.concat([A.log_returns(s)[c] for s in sims])
        bins = np.linspace(-0.012, 0.012, 49)
        ax[1, j].hist(pooled, bins=bins, density=True, alpha=0.5, color="tab:orange",
                      label="синтетичні")
        ax[1, j].hist(rr[c], bins=bins, density=True, alpha=0.5, color="k", label="реальні")
        ax[1, j].set_title("Розподіл приростів (log)")
        ax[1, j].legend(fontsize=8)
        acfs = np.array([acf(A.log_returns(s)[c], nlags=15) for s in sims])
        lags = np.arange(16)
        ax[2, j].fill_between(lags, np.percentile(acfs, 2.5, 0), np.percentile(acfs, 97.5, 0),
                              color="tab:orange", alpha=0.3, label="95% інтервал синтетичних")
        ax[2, j].plot(lags, acf(rr[c], nlags=15), "k-o", ms=3, label="реальні")
        ax[2, j].set_title("ACF приростів")
        ax[2, j].legend(fontsize=8)
    for a in ax.ravel():
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)