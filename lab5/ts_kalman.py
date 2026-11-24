"""Фільтр Калмана alfa-beta (m=2) та alfa-beta-gamma (m=3) з Лр3 - використовується
як представник методів статистичного навчання при порівнянні з ковзним вікном."""
import math

import numpy as np


def model_matrices(m):
    if m == 2:
        F = np.array([[1, 1], [0, 1]], float)
        Qn = np.array([[1 / 3, 1 / 2], [1 / 2, 1]])
    else:
        F = np.array([[1, 1, .5], [0, 1, 1], [0, 0, 1]], float)
        Qn = np.array([[1 / 20, 1 / 8, 1 / 6], [1 / 8, 1 / 3, 1 / 2], [1 / 6, 1 / 2, 1]])
    H = np.zeros(m)
    H[0] = 1.0
    return F, H, Qn


def estimate_R(z):
    """Робастна оцінка дисперсії шуму за третіми різницями (усувають квадратичний тренд)."""
    d = np.diff(z, 3)
    k = 3.5
    c = 1 - 2 * k * np.exp(-k * k / 2) / np.sqrt(2 * np.pi) / math.erf(k / np.sqrt(2))
    s_init = np.quantile(np.abs(d - np.median(d)), 0.4) / 0.6745
    keep = np.abs(d - np.median(d)) <= k * max(s_init, 1e-12)
    for _ in range(30):
        med = np.median(d[keep])
        s0 = 1.4826 * np.median(np.abs(d[keep] - med))
        new = np.abs(d - med) <= k * max(s0, 1e-12)
        if np.array_equal(new, keep):
            break
        keep = new
    return max(float(np.var(d[keep]) / c / 20.0), 1e-12)


def init_state(z, m, R):
    w = max(10, 3 * m + 4)
    tau = np.arange(w, dtype=float)
    X = np.column_stack([tau ** j / math.factorial(j) for j in range(m)])
    coef, *_ = np.linalg.lstsq(X, z[:w], rcond=None)
    return coef, R * np.linalg.inv(X.T @ X)


def run(z, m, R, q):
    """Проганяє фільтр; повертає (оцінки, кінцевий стан, інновації, S)."""
    z = np.asarray(z, float)
    n = len(z)
    F, H, Qn = model_matrices(m)
    Q = q * Qn
    x, P = init_state(z, m, R)
    est, nu, S_arr = np.zeros(n), np.zeros(n), np.zeros(n)
    for k in range(n):
        if k > 0:
            x = F @ x
            P = F @ P @ F.T + Q
        S = float(P[0, 0] + R)
        v = z[k] - x[0]
        K = P[:, 0] / S
        x = x + K * v
        P = (np.eye(m) - np.outer(K, H)) @ P
        P = 0.5 * (P + P.T)
        est[k], nu[k], S_arr[k] = x[0], v, S
    return est, x, nu, S_arr


def ml_q(z, m, R, init_frac=0.2):
    """q - максимальна правдоподібність інновацій на початковому відрізку."""
    seg = z[:max(40, int(init_frac * len(z)))]
    best = (np.inf, R * 1e-6)
    for ratio in np.logspace(-9, 1, 31):
        _, _, nu, S = run(seg, m, R, ratio * R)
        nll = float(np.sum(np.log(S) + nu ** 2 / S))
        if nll < best[0]:
            best = (nll, ratio * R)
    return best[1]


def extrapolate(x, m, h):
    """Прогноз станом: x_{T+h} = (F^h x)[0]."""
    F, _, _ = model_matrices(m)
    out = np.zeros(h)
    state = x.copy()
    for i in range(h):
        state = F @ state
        out[i] = state[0]
    return out