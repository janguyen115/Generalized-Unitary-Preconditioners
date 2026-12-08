"""Pitzer et al. Table I metrics under plausible readings of Section III."""
import numpy as np, pandas as pd, gzip
import os
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data') + os.sep

def load(name):
    if name.endswith('_x'): return load(name[:-2])[:, :-1]
    if name == 'traffic': return np.loadtxt(gzip.open(D+'traffic.txt.gz'), delimiter=',')
    if name == 'solar': return np.loadtxt(gzip.open(D+'solar_AL.txt.gz'), delimiter=',')
    if name == 'wine_red': return pd.read_csv(D+'wine_red.tsv.gz', sep='\t').to_numpy(float)
    if name == 'wine_white': return pd.read_csv(D+'wine_white.tsv.gz', sep='\t').to_numpy(float)
    if name == 'electricity': return np.loadtxt(gzip.open(D+'electricity.txt.gz'), delimiter=',')
    if name == 'exchange': return np.loadtxt(gzip.open(D+'exchange_rate.txt.gz'), delimiter=',')

def windows(S, L=28, max_n=None, stride=1):
    T = S.shape[0]; starts = np.arange(0, T - L, stride)
    if max_n and len(starts) > max_n: starts = starts[np.linspace(0, len(starts)-1, max_n).astype(int)]
    X = np.stack([S[s:s+L] for s in starts]); Y = S[starts + L]
    return X, Y

def pca_reduce(A, r):
    A = A - A.mean(0)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    if isinstance(r, float):  # variance fraction
        c = np.cumsum(s**2) / np.sum(s**2); r = int(np.searchsorted(c, r) + 1)
    r = min(r, len(s)); return U[:, :r] * s[:r], r

def whitened_sv(Xf, Y, rx, ry):
    Xr, _ = pca_reduce(Xf, rx); Yr, _ = pca_reduce(Y, ry)
    def white(A):
        C = A.T @ A / len(A); w, V = np.linalg.eigh(C); w = np.maximum(w, 1e-12)
        return A @ V @ np.diag(w ** -0.5) @ V.T
    C = white(Xr).T @ white(Yr) / len(Xr)
    return np.linalg.svd(C, compute_uv=False)

def H(p):
    p = np.asarray(p, float); p = p / p.sum(); n = len(p); q = p[p > 0]
    return float(-(q * np.log(q)).sum() / np.log(n))

def cer(vals, a=0.95):
    v = np.sort(np.asarray(vals, float))[::-1] ** 2; c = np.cumsum(v) / v.sum()
    return int(np.searchsorted(c, a) + 1)

def freq_energy(X, Y, full=False):
    Xc = X - X.mean(0); Yc = Y - Y.mean(0)
    F = np.fft.fft(Xc, axis=1, norm='ortho') if full else np.fft.rfft(Xc, axis=1, norm='ortho')
    C = np.einsum('nwc,nd->wcd', F.conj(), Yc) / len(X)
    return (np.abs(C) ** 2).sum(axis=(1, 2))
