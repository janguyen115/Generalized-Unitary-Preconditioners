"""Pre-training metrics for the replicated pipeline (L=28): paper-style ER (window-centred, per-coefficient energy,
H_t from whitened CCA spectrum with PCA rank 32) and the common per-coefficient metric (H_t over time indices)."""
import numpy as np, json, sys
sys.argv = ['x']; import rep
from pmetrics import whitened_sv, H
L = 28; frac = float(__import__('os').environ.get('FRAC', '0.05'))
def coef_energy(U, Y):
    Uc = U - U.mean(0); Yc = Y - Y.mean(0)
    C = np.einsum('njc,nd->jcd', Uc.conj() if np.iscomplexobj(Uc) else Uc, Yc) / len(U)
    return (np.abs(C) ** 2).sum(axis=(1, 2))
out = {}
for name in ['traffic', 'solar', 'wine_red', 'wine_white', 'etth1', 'exch_ret', 'syn_periodic', 'syn_markov', 'syn_transient']:
    S = rep.get_series(name, 32); X, Y = rep.make_windows(S, L)
    ntr = int(frac * len(X)); X, Y = X[:ntr], Y[:ntr]
    mu, sd = S[:int(frac * len(S))].mean(0), S[:int(frac * len(S))].std(0) + 1e-8
    X = (X - mu) / sd; Y = (Y - mu) / sd
    Xw = X - X.mean(1, keepdims=True)
    T = {'fft': np.fft.rfft(Xw, axis=1, norm='ortho'), 'dct': np.einsum('jl,nlc->njc', rep.MATS['dct'](L), Xw),
         'dwt': np.einsum('jl,nlc->njc', rep.MATS['dwt'](L), Xw)}
    e = {k: coef_energy(v, Y) for k, v in T.items()}
    e = {k: (v[1:] if k in ('fft', 'dct') else v[v > 1e-12 * v.max()]) for k, v in e.items()}   # drop the zero DC/approx term
    Ht_paper = H(whitened_sv(Xw.reshape(len(Xw), -1), Y, 32, 32))
    Ht_common = H(coef_energy(Xw, Y))
    out[name] = {'Ht_paper': Ht_paper, 'Ht_common': Ht_common, **{f'H_{k}': H(v) for k, v in e.items()}}
    r = out[name]
    print(f"{name:14s} Ht_paper={Ht_paper:.2f} Ht_common={Ht_common:.2f} " + ' '.join(f"ER_{k}(paper)={r['H_'+k]/Ht_paper:.2f}" for k in T) + ' | ' + ' '.join(f"ER_{k}(common)={r['H_'+k]/Ht_common:.2f}" for k in T), flush=True)
json.dump(out, open(f'p4metrics_{frac}.json', 'w'), indent=1)
