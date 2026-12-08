import numpy as np, pandas as pd, gzip
import os
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data') + os.sep
rng0 = np.random.default_rng(0)

def standardize(S, n_train):
    mu = S[:n_train].mean(0); sd = S[:n_train].std(0) + 1e-8
    return (S - mu) / sd

def solar(n_ch=8):
    S = np.loadtxt(gzip.open(D + 'solar_AL.txt.gz'), delimiter=',')
    ch = np.random.default_rng(0).choice(S.shape[1], n_ch, replace=False)
    return S[:, ch]

def exchange():
    return np.loadtxt(gzip.open(D + 'exchange_rate.txt.gz'), delimiter=',')

def ett(name='ETTh1'):
    return pd.read_csv(D + f'{name}.csv').iloc[:, 1:].to_numpy(float)

def wine():
    return pd.read_csv(D + 'wine_red.tsv.gz', sep='\t').to_numpy(float)

def syn_periodic(T=20000, d=4, seed=0, ongrid=False, L=32):
    r = np.random.default_rng(seed); t = np.arange(T)
    S = np.zeros((T, d))
    for c in range(d):
        for _ in range(2):
            P = r.choice([8, 16, 32]) if ongrid else r.uniform(6, 40)
            S[:, c] += r.uniform(0.5, 1.5) * np.sin(2 * np.pi * t / P + r.uniform(0, 2 * np.pi))
    return S + 0.3 * r.standard_normal((T, d))

def syn_markov(T=20000, d=4, rho=0.98, seed=0):
    r = np.random.default_rng(seed); S = np.zeros((T, d)); e = r.standard_normal((T, d))
    for t in range(1, T): S[t] = rho * S[t - 1] + e[t]
    A = r.standard_normal((d, d)) / np.sqrt(d)
    return S @ A.T

def syn_transient(T=20000, d_in=3, seed=0, delay=8, width=8, rate=0.05):
    """Sparse random-amplitude events in driver channels; response = delayed block sum of drivers."""
    r = np.random.default_rng(seed)
    Xd = (r.random((T, d_in)) < rate) * r.normal(0, 3, (T, d_in)) + 0.1 * r.standard_normal((T, d_in))
    w = r.uniform(0.5, 1.5, d_in)
    y = np.zeros(T)
    for t in range(delay + width, T):
        y[t] = (Xd[t - delay - width + 1: t - delay + 1] @ w).sum()   # lags delay..delay+width-1
    y += 0.3 * r.standard_normal(T)
    return np.column_stack([Xd, y])

def lstnet(name, n_ch=8, agg=1):
    S = np.loadtxt(gzip.open(D + f'{name}.txt.gz'), delimiter=',')
    if agg > 1:
        T = S.shape[0] // agg * agg
        S = S[:T].reshape(-1, agg, S.shape[1]).mean(1)
    ch = np.random.default_rng(0).choice(S.shape[1], min(n_ch, S.shape[1]), replace=False)
    return S[:, ch]

def syn_periodic2(T=20000, d=4, seed=0, periods=(24, 12, 8, 6), noise=0.3):
    r = np.random.default_rng(seed); t = np.arange(T); S = np.zeros((T, d))
    for c in range(d):
        for P in r.choice(periods, 2, replace=False):
            S[:, c] += r.uniform(0.5, 1.5) * np.sin(2 * np.pi * t / P + r.uniform(0, 2 * np.pi))
    return S + noise * r.standard_normal((T, d))
