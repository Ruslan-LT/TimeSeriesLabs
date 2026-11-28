"""Візуалізація Лр6."""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf


def plot_overview(tag, name, idx, y, n_tr, fitted, hold, ext, shortlist, sel_name, path):
    """hold = {'fc','lo','hi','naive'}, ext = {h: (fc, lo, hi)}."""
    fig, ax = plt.subplots(2, 2, figsize=(15, 9))
    a = ax[0, 0]
    a.plot(idx, y, color="lightgray", lw=1.5, label="дані")
    a.plot(idx[:n_tr], fitted, "tab:blue", lw=1.2, label=f"{sel_name}: згладжування (навчання)")
    a.axvline(idx[n_tr], color="k", ls=":")
    a.set_title(f"{name}: дані та експоненціальне згладжування")
    a.legend(fontsize=8)
    a = ax[0, 1]
    sl = shortlist.sort_values("AICc")
    cols = ["tab:green" if m == sel_name else "tab:gray" for m in sl["модель"]]
    a.barh(sl["модель"], sl["AICc"] - sl["AICc"].min(), color=cols)
    a.invert_yaxis()
    a.set_title("Кандидати (shortlist): ΔAICc відносно кращого; зелений = обрано за CV")
    a.set_xlabel("ΔAICc")
    a = ax[1, 0]
    a.plot(idx, y, "k", lw=1.2, label="факт")
    a.plot(idx[n_tr:], hold["fc"], "tab:red", lw=1.8, label=f"{sel_name}")
    a.fill_between(idx[n_tr:], hold["lo"], hold["hi"], color="tab:red", alpha=0.15,
                   label="95% ІД")
    a.plot(idx[n_tr:], np.full(len(hold["fc"]), hold["naive"]), "gray", ls="--", label="Naive")
    a.set_title("Hold-out: прогноз на 0.5 довжини навчальної вибірки")
    a.legend(fontsize=8)
    a = ax[1, 1]
    n = len(y)
    a.plot(idx, y, "k", lw=1.2, label="факт")
    colors = {0.5: "tab:orange", 1.0: "tab:purple"}
    for f, (fc, lo, hi) in sorted(ext.items(), reverse=True):
        fidx = np.arange(1, len(fc) + 1)
        d = idx[-1] + (idx[1] - idx[0]) * fidx
        a.plot(d, fc, color=colors[f], lw=1.6, label=f"екстраполяція {f}n ({len(fc)} дн.)")
        a.fill_between(d, lo, hi, color=colors[f], alpha=0.12)
    a.set_title("Екстраполяція на повній вибірці з 95% ІД")
    a.legend(fontsize=8)
    for x in ax.ravel():
        x.grid(alpha=0.3)
    fig.suptitle(f"{name}", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_resid(name, resid, path):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(resid, lw=0.8)
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_title(f"{name}: залишки")
    plot_acf(resid, lags=30, ax=ax[1], title="ACF залишків")
    stats.probplot(resid, plot=ax[2])
    ax[2].set_title("QQ-графік залишків")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)