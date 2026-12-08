import numpy as np, sys
from pmetrics import *
paper = {'traffic': (7, .72), 'solar': (2, .55), 'wine_red': (9, .97), 'wine_white': (8, .97)}
def white(A):
    C = A.T @ A / len(A); w, V = np.linalg.eigh(C); w = np.maximum(w, 1e-10)
    return A @ V @ np.diag(w ** -0.5) @ V.T
for name in sys.argv[1].split(','):
    S = load(name)
    if name in ('traffic', 'solar'):
        S = S[:, np.random.default_rng(0).choice(S.shape[1], 32, replace=False)] if len(sys.argv) > 2 else S
    Sz = (S - S.mean(0)) / (S.std(0) + 1e-8)
    X, Y = windows(Sz, 28, max_n=6000)
    Xc = X - X.mean(0); Yc = Y - Y.mean(0)
    res = {}
    for full in (False, True):
        F = np.fft.fft(Xc, axis=1, norm='ortho') if full else np.fft.rfft(Xc, axis=1, norm='ortho')
        e_raw, e_wht, e_cor = [], [], []
        Yw = white(Yc)
        for w in range(F.shape[1]):
            Z = np.concatenate([F[:, w].real, F[:, w].imag], 1); Z = Z[:, Z.std(0) > 1e-9]
            e_raw.append((np.abs(F[:, w].conj().T @ Yc / len(X)) ** 2).sum())
            e_wht.append(((white(Z).T @ Yw / len(X)) ** 2).sum())
            Zs = Z / Z.std(0); e_cor.append(((Zs.T @ (Yc / Yc.std(0)) / len(X)) ** 2).sum())
        tag = 28 if full else 15
        for k, e in [('raw', e_raw), ('whitened', e_wht), ('corr', e_cor), ('raw_noDC', e_raw[1:])]:
            res[f'{k}{tag}'] = (H(e), cer(e))
    print(name, 'paper (CERf, Hf) =', paper[name])
    for k, (h, c) in res.items(): print(f'   {k:14s} Hf={h:.2f} CERf={c}')
