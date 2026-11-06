"""
Лабораторна робота №3. Статистичне навчання за динамічним Time Series.
Рівень II (група вимог 1 + 2).

"""
import math
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEED = 42
N = 1000
QUAD_A, QUAD_B, QUAD_C = 0.0001, 0.02, 5.0
EXP_SCALE = 2.0
NORM_MU, NORM_SIGMA = 0.0, 2.0
ANOM_FRAC = 0.05
ANOM_MAG = (8.0, 15.0)                 # амплітуда викидів у sigma

GATE = 5.0                             # поріг gate (у sigma інновації)
MAX_CONSEC = 3                         # >=3 підряд виходів = зміна режиму, а не аномалія
NIS_WINDOW = 20                        # вікно для оцінки узгодженості (fading memory)
INIT_FRAC = 0.2                        # частка ряду для ML-оцінки q
WARMUP = 50                            # точки, що не враховуються в метриках

REAL_FILE = "Oschadbank.xlsx"
REAL_COLUMNS = ["Купівля", "Продаж", "Нбу"]

rng = np.random.default_rng(SEED)


# ========================== Фільтр Калмана ==================================
def model_matrices(m):
    """m=2: alfa-beta (положення, швидкість); m=3: alfa-beta-gamma (+ прискорення).
    Крок дискретизації dt = 1."""
    if m == 2:
        F = np.array([[1, 1], [0, 1]], float)
        Qn = np.array([[1 / 3, 1 / 2], [1 / 2, 1]])                 # білий шум прискорення
    else:
        F = np.array([[1, 1, .5], [0, 1, 1], [0, 0, 1]], float)
        Qn = np.array([[1 / 20, 1 / 8, 1 / 6],
                       [1 / 8, 1 / 3, 1 / 2],
                       [1 / 6, 1 / 2, 1]])                           # білий шум ривка
    H = np.zeros(m)
    H[0] = 1.0
    return F, H, Qn


def estimate_R(z):
    """Робастна оцінка дисперсії вимірювального шуму. Третя різниця усуває
    квадратичний тренд, а дисперсія 3-ї різниці білого шуму = 20*sigma^2.
    Аномалії відсікаються ітеративним трімінгом (медіана + MAD)."""
    d = np.diff(z, 3)
    keep = np.ones(len(d), bool)
    k = 3.5
    c = 1 - 2 * k * np.exp(-k * k / 2) / np.sqrt(2 * np.pi) / math.erf(k / np.sqrt(2))
    # початковий масштаб: 40%-квантиль |d - med| (при частці аномалій до ~20% він
    # відповідає медіані "чистих" різниць: 0.4/0.8 = 0.5 -> 0.6745 sigma)
    s_init = np.quantile(np.abs(d - np.median(d)), 0.4) / 0.6745
    keep = np.abs(d - np.median(d)) <= k * max(s_init, 1e-12)
    for _ in range(30):                               # c - поправка на усічення нормального закону
        med = np.median(d[keep])
        s0 = 1.4826 * np.median(np.abs(d[keep] - med))
        new_keep = np.abs(d - med) <= k * max(s0, 1e-12)
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    return float(np.var(d[keep]) / c / 20.0)


def init_state(z, m, R):
    """Початковий стан за МНК на перших w точках: [x, v, a] у t=0 та
    коваріація P0 = R (X^T X)^-1."""
    w = max(10, 3 * m + 4)
    tau = np.arange(w, dtype=float)
    X = np.column_stack([tau ** j / math.factorial(j) for j in range(m)])
    keep = np.ones(w, bool)
    for _ in range(2):                                 # одна ітерація відсікання викидів
        coef, *_ = np.linalg.lstsq(X[keep], z[:w][keep], rcond=None)
        r = z[:w] - X @ coef
        s = 1.4826 * np.median(np.abs(r - np.median(r)))
        keep = np.abs(r - np.median(r)) <= 4 * max(s, 1e-9)
    P0 = R * np.linalg.inv(X[keep].T @ X[keep])
    return coef, P0


def kalman(z, m, R, q, adaptive=False, gate=True):
    """Рекурентний фільтр Калмана з компенсацією аномалій та (опц.) адаптивною
    пам'яттю. Повертає словник із оцінками, інноваціями, прапорцями аномалій."""
    z = np.asarray(z, float)
    n = len(z)
    F, H, Qn = model_matrices(m)
    Q = q * Qn
    x, P = init_state(z, m, R)
    est, nu_arr, S_arr = np.zeros(n), np.full(n, np.nan), np.full(n, np.nan)
    anom, lam_arr = np.zeros(n, bool), np.ones(n)
    gains = np.zeros((n, m))
    win, win_nu, win_S, lam, consec = [], [], [], 1.0, 0
    for k in range(n):
        if k > 0:
            x = F @ x
            P = lam * (F @ P @ F.T) + Q                 # fading memory: lam >= 1
        S = float(P[0, 0] + R)
        nu = z[k] - x[0]
        nis = nu * nu / S
        gated = gate and nis > GATE ** 2
        consec = consec + 1 if gated else 0
        accept = (not gated) or consec >= MAX_CONSEC
        if accept:
            K = P[:, 0] / S
            x = x + K * nu
            P = (np.eye(m) - np.outer(K, H)) @ P
            P = 0.5 * (P + P.T)
            gains[k] = K
            nu_arr[k], S_arr[k] = nu, S
            win.append(nis)
            win_nu.append(nu)
            win_S.append(S)
            consec = 0
        else:
            anom[k] = True                             # компенсація: оцінка = прогноз
        est[k] = x[0]
        if adaptive and len(win) >= NIS_WINDOW:
            # Виявлення розходження = систематичний зсув інновацій. Статистика
            # sum(nu)/sqrt(sum(S)) у вікні ~ N(0,1) для узгодженого фільтра
            # (середнє W значень наближено нормальне за ЦГТ навіть для
            # асиметричного шуму). Якщо |z| > 3 - збільшуємо пам'ять:
            # lambda = середнє NIS у вікні (>1), інакше lambda = 1.
            zb = np.sum(win_nu[-NIS_WINDOW:]) / np.sqrt(np.sum(win_S[-NIS_WINDOW:]))
            mean_nis = float(np.mean(win[-NIS_WINDOW:]))
            lam = max(1.0, mean_nis) if abs(zb) > 3.0 else 1.0
        lam_arr[k] = lam
    return {"est": est, "nu": nu_arr, "S": S_arr, "anom": anom,
            "lam": lam_arr, "gains": gains}


def ml_q(z, m, R):
    """q (інтенсивність шуму процесу) - максимальна правдоподібність інновацій
    на початковому відрізку: min sum(log S + nu^2/S)."""
    seg = z[:max(40, int(INIT_FRAC * len(z)))]
    best = (np.inf, None)
    for ratio in np.logspace(-9, 1, 31):
        r = kalman(seg, m, R, ratio * R)
        ok = ~np.isnan(r["nu"])
        nll = float(np.sum(np.log(r["S"][ok]) + r["nu"][ok] ** 2 / r["S"][ok]))
        if nll < best[0]:
            best = (nll, ratio * R)
    return best[1]


# ============================ Метрики =======================================
def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def innov_stats(res):
    nu = res["nu"][WARMUP:]
    nu = nu[~np.isnan(nu)]
    mean, std = nu.mean(), nu.std(ddof=1)
    se = std / np.sqrt(len(nu))
    ac1 = float(np.corrcoef(nu[:-1], nu[1:])[0, 1])
    return {"mean_nu": mean, "t": mean / se, "rms_nu": float(np.sqrt(np.mean(nu ** 2))),
            "ac1": ac1}


def build_filters(z):
    R = estimate_R(z)
    out = {}
    for m, name in ((2, "alfa-beta"), (3, "alfa-beta-gamma")):
        q = ml_q(z, m, R)
        out[f"{name} (фікс.)"] = kalman(z, m, R, q, adaptive=False)
        out[f"{name} (адапт.)"] = kalman(z, m, R, q, adaptive=True)
    return R, out


def choose_filter(filters):
    """Обґрунтування вибору (п.5 групи 1): серед фільтрів із фіксованими
    параметрами обирається той, що має менший RMS прогнозу на 1 крок."""
    fixed = {k: v for k, v in filters.items() if "фікс" in k}
    scores = {k: innov_stats(v)["rms_nu"] for k, v in fixed.items()}
    best = min(scores, key=scores.get)
    return best, scores


# =========================== Синтетичні дані ================================
def trend_quad(t):
    t = np.asarray(t, float)
    return QUAD_A * t ** 2 + QUAD_B * t + QUAD_C


def trend_regime(t, t1):
    """Квадратичне зростання, після t1 прискорення змінює знак (-2x) -
    зміна динаміки процесу (джерело ефекту розходження)."""
    t = np.asarray(t, float)
    v1 = 2 * QUAD_A * t1 + QUAD_B
    return np.where(t < t1, trend_quad(t),
                    trend_quad(t1) + v1 * (t - t1) - 2 * QUAD_A * (t - t1) ** 2)


def inject_anomalies(y, sigma):
    y = y.copy()
    k = int(ANOM_FRAC * len(y))
    idx = rng.choice(np.arange(WARMUP, len(y)), size=k, replace=False)
    y[idx] += rng.choice([-1, 1], size=k) * rng.uniform(*ANOM_MAG, size=k) * sigma
    mask = np.zeros(len(y), bool)
    mask[idx] = True
    return y, mask


def run_scenario(title, trend, noise_kind, tag):
    t = np.arange(N)
    if noise_kind == "нормальна":
        noise, sigma, noise_mean = rng.normal(NORM_MU, NORM_SIGMA, N), NORM_SIGMA, NORM_MU
    else:
        noise, sigma, noise_mean = rng.exponential(EXP_SCALE, N), EXP_SCALE, EXP_SCALE
    ref = trend + noise_mean                         # еталон = тренд + M(шуму)
    z, true_mask = inject_anomalies(trend + noise, sigma)

    print("\n" + "=" * 74)
    print(f"СИНТЕТИКА: {title}")
    print("=" * 74)
    R, filters = build_filters(z)
    print(f"Оцінка R (за 3-ми різницями): sigma = {np.sqrt(R):.3f} (теор. {sigma:.3f}); "
          f"аномалій внесено: {true_mask.sum()}")

    best, scores = choose_filter(filters)
    print("\nВибір фільтра за RMS прогнозу на 1 крок (фіксовані параметри):")
    for k, v in scores.items():
        print(f"  {k:28} RMS_nu = {v:.4f}")
    print(f"=> обрано базовий фільтр: {best}")

    print(f"\n{'фільтр':28}{'RMSE':>8}{'bias':>9}{'mean ν':>9}{'t(ν)':>7}"
          f"{'ac1(ν)':>8}{'TP':>5}{'FP':>5}{'FN':>5}")
    print(f"{'сирий вимір (без фільтра)':28}{rmse(z[WARMUP:], ref[WARMUP:]):>8.3f}")
    for name, r in filters.items():
        e = r["est"][WARMUP:] - ref[WARMUP:]
        st = innov_stats(r)
        a = r["anom"]
        tp, fp, fn = int((a & true_mask).sum()), int((a & ~true_mask).sum()), \
            int((~a & true_mask).sum())
        print(f"{name:28}{np.sqrt(np.mean(e**2)):>8.3f}{e.mean():>9.3f}"
              f"{st['mean_nu']:>9.3f}{st['t']:>7.2f}{st['ac1']:>8.2f}{tp:>5}{fp:>5}{fn:>5}")

    # --- графіки ---
    fig, ax = plt.subplots(3, 1, figsize=(12, 11), sharex=True)
    ax[0].plot(t, z, lw=0.5, color="gray", label="вимірювання з аномаліями")
    ax[0].plot(t, ref, "k--", lw=1.2, label="еталон (тренд + M шуму)")
    cols = {"alfa-beta (фікс.)": "tab:orange", "alfa-beta-gamma (фікс.)": "tab:blue",
            "alfa-beta (адапт.)": "tab:red", "alfa-beta-gamma (адапт.)": "tab:green"}
    for name, r in filters.items():
        ax[0].plot(t, r["est"], lw=1.3, color=cols[name], label=name)
    ax[0].set_ylim(np.percentile(z, 1) - 10, np.percentile(z, 99) + 10)
    ax[0].set_title(f"Фільтрація: {title}")
    ax[0].legend(ncol=3, fontsize=8)
    ax[0].grid(alpha=0.3)
    for name, r in filters.items():
        ax[1].plot(t, r["est"] - ref, lw=1, color=cols[name], label=name)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_title("Помилка оцінки відносно еталона (розходження = систематичний дрейф)")
    ax[1].legend(ncol=2, fontsize=8)
    ax[1].grid(alpha=0.3)
    ax[2].plot(t, filters["alfa-beta (адапт.)"]["lam"], color="tab:red", label="λ (alfa-beta)")
    ax[2].plot(t, filters["alfa-beta-gamma (адапт.)"]["lam"], color="tab:green",
               label="λ (alfa-beta-gamma)")
    ax[2].set_yscale("log")
    ax[2].set_title("Адаптивний коефіцієнт пам'яті λ(k) (λ>1 - фільтр виявив розходження)")
    ax[2].legend()
    ax[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"fig3_synth_{tag}.png", dpi=150)


# ============================ Реальні дані ==================================
def to_number(s):
    return pd.to_numeric(s.astype(str).str.replace(",", ".").str.replace(" ", ""),
                         errors="coerce")


def load_real():
    if not os.path.exists(REAL_FILE):
        print(f"\n[!] Файл '{REAL_FILE}' не знайдено - реальні дані пропущено.")
        return None
    df = pd.read_excel(REAL_FILE)
    df["dt"] = pd.to_datetime(df["Дата"].astype(str) + " " + df["Час"].astype(str),
                              format="%d.%m.%Y %H:%M:%S", errors="coerce")
    df = df.dropna(subset=["dt"]).sort_values("dt")
    df = df.drop_duplicates(subset="Дата", keep="last").set_index("dt")
    num = df.drop(columns=["Дата", "Час"]).apply(to_number)
    return num[REAL_COLUMNS].dropna(how="all")


def run_real():
    data = load_real()
    if data is None:
        return
    print("\n" + "=" * 74)
    print(f"РЕАЛЬНІ ДАНІ: {len(data)} спостережень, "
          f"{data.index.min().date()} - {data.index.max().date()}")
    print("=" * 74)
    fig, axes = plt.subplots(len(data.columns), 1, figsize=(12, 4.2 * len(data.columns)),
                             squeeze=False)
    for k, col in enumerate(data.columns):
        z = data[col].dropna().to_numpy()
        t = np.arange(len(z))
        R, filters = build_filters(z)
        best, scores = choose_filter(filters)
        naive = z[WARMUP:] - z[WARMUP - 1:-1]
        print(f"\n--- {col}: sigma шуму (оцінка) = {np.sqrt(R):.4f} ---")
        print(f"Обрано базовий фільтр за RMS_nu: {best} "
              f"({', '.join(f'{a}: {b:.4f}' for a, b in scores.items())})")
        print(f"{'фільтр':28}{'RMS_nu':>9}{'mean ν':>9}{'t(ν)':>7}{'ac1(ν)':>8}{'аном.':>7}")
        print(f"{'naive (z[k]-z[k-1])':28}{np.sqrt(np.mean(naive**2)):>9.4f}")
        for name, r in filters.items():
            st = innov_stats(r)
            print(f"{name:28}{st['rms_nu']:>9.4f}{st['mean_nu']:>9.4f}{st['t']:>7.2f}"
                  f"{st['ac1']:>8.2f}{int(r['anom'].sum()):>7}")
        ax = axes[k, 0]
        ax.plot(t, z, lw=0.7, color="gray", label=col)
        ax.plot(t, filters["alfa-beta (фікс.)"]["est"], lw=1.3, color="tab:orange",
                label="alfa-beta (фікс.)")
        ax.plot(t, filters["alfa-beta-gamma (фікс.)"]["est"], lw=1.3, color="tab:blue",
                label="alfa-beta-gamma (фікс.)")
        ax.plot(t, filters["alfa-beta-gamma (адапт.)"]["est"], lw=1.6, color="tab:green",
                label="alfa-beta-gamma (адапт.)")
        ax.set_title(f"Реальні дані: {col}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("fig3_real.png", dpi=150)


if __name__ == "__main__":
    run_scenario("квадратичний тренд + нормальна похибка",
                 trend_quad(np.arange(N)), "нормальна", "quad_norm")
    run_scenario("квадратичний тренд + експоненційна похибка",
                 trend_quad(np.arange(N)), "експоненційна", "quad_exp")
    run_scenario("зміна динаміки процесу + нормальна похибка",
                 trend_regime(np.arange(N), int(0.6 * N)), "нормальна", "regime")
    run_real()
    plt.show()