"""Replication harness for Pitzer et al. Fig. 1 (none / random rotation / FFT), configurable unstated details."""
import numpy as np, torch, torch.nn as nn, json, sys, time
from pmetrics import load
torch.set_num_threads(1)
import sys as _s, os as _os; _s.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from scipy.fft import dct as _dct
import pywt, warnings; warnings.filterwarnings('ignore')
def _dwt(L, level=2):
    cols = [np.concatenate(pywt.wavedec(np.eye(L)[i], 'haar', mode='periodization', level=level)) for i in range(L)]
    return np.array(cols).T
MATS = {'dct': lambda L: _dct(np.eye(L), type=2, norm='ortho', axis=0), 'dwt': _dwt}

DEFAULT = dict(L=28, act='relu', readout='final', nres=100, sr=0.9, insc=0.5, leak=1.0, density=0.1,
               fft='bin', center='none', split='chrono', k=8, lr=5e-3, epochs=50, batch=128,
               max_test=4000, nch=32, scale='z', pred_hidden=32, state_norm=True)

def get_series(name, nch):
    import data as gd
    extra = {'etth1': lambda: gd.ett('ETTh1'), 'exch_ret': lambda: np.diff(np.log(gd.exchange()), axis=0),
             'syn_periodic': lambda: gd.syn_periodic2(seed=0), 'syn_markov': lambda: gd.syn_markov(seed=0),
             'syn_transient': lambda: gd.syn_transient(seed=0, delay=4, width=4)}
    S = extra[name]() if name in extra else load(name)
    if name in ('traffic', 'solar', 'electricity') and nch and S.shape[1] > nch:
        S = S[:, np.random.default_rng(0).choice(S.shape[1], nch, replace=False)]
    return S

def make_windows(S, L):
    idx = np.arange(len(S) - L)[:, None] + np.arange(L + 1)[None, :]
    W = S[idx]; return W[:, :L], W[:, L]

def to_sequence(X, cond, cfg, R):
    """X: (N, L, d). Returns the ESN input sequence (N, steps, features)."""
    if cfg['center'] == 'window': X = X - X.mean(1, keepdims=True)
    if cond == 'none': return X
    if cond in ('nonepair', 'randompair'):   # time domain / random rotation, two samples per step (14 steps)
        Z = X if cond == 'nonepair' else np.einsum('jl,nlc->njc', R, X); n, L, d = Z.shape
        return Z.reshape(n, L // 2, 2, d).transpose(0, 1, 3, 2).reshape(n, L // 2, 2 * d)
    if cond == 'random': return np.einsum('jl,nlc->njc', R, X)
    if cond in ('dct', 'dwt'): return np.einsum('jl,nlc->njc', MATS[cond](X.shape[1]), X)
    if cond == 'fftreal':   # real orthonormal DFT, one coefficient per step (same layout as DCT/DWT)
        from transforms import dft_real_matrix
        return np.einsum('jl,nlc->njc', dft_real_matrix(X.shape[1]), X)
    if cond in ('dctpair', 'dwtpair'):   # two consecutive coefficients per step (same layout as FFT bins)
        Z = np.einsum('jl,nlc->njc', MATS[cond[:3]](X.shape[1]), X); n, L, d = Z.shape
        return Z.reshape(n, L // 2, 2, d).transpose(0, 1, 3, 2).reshape(n, L // 2, 2 * d)
    if cond == 'fft':
        if cfg['fft'] == 'bin':      # one rfft bin per step, features [Re, Im]
            F = np.fft.rfft(X, axis=1, norm='ortho'); return np.concatenate([F.real, F.imag], 2)
        if cfg['fft'] == 'full':     # one fft bin per step (all L bins), features [Re, Im]
            F = np.fft.fft(X, axis=1, norm='ortho'); return np.concatenate([F.real, F.imag], 2)
        if cfg['fft'] == 'stack':    # Re bins then Im bins along the step axis
            F = np.fft.fft(X, axis=1, norm='ortho'); return np.concatenate([F.real, F.imag], 1)
        if cfg['fft'] == 'flat':     # rfft bins, Re and Im of all channels as one step each? (bins as steps, Re/Im interleaved)
            F = np.fft.rfft(X, axis=1, norm='ortho'); Z = np.stack([F.real, F.imag], 2); return Z.reshape(len(X), -1, X.shape[2])
    raise ValueError(cond)

def reservoir(d_in, seed, cfg):
    r = np.random.default_rng(1000 + seed); n = cfg['nres']
    W = r.uniform(-1, 1, (n, n)) * (r.random((n, n)) < cfg['density'])
    W *= cfg['sr'] / np.max(np.abs(np.linalg.eigvals(W)))
    return W, r.uniform(-cfg['insc'], cfg['insc'], (n, d_in)), r.uniform(-0.1, 0.1, n)

def states(U, res, cfg):
    W, Win, b = res; a = cfg['leak']; f = (lambda z: np.maximum(z, 0)) if cfg['act'] == 'relu' else np.tanh
    h = np.zeros((len(U), W.shape[0])); acc = []; tot = 0
    for j in range(U.shape[1]):
        h = (1 - a) * h + a * f(h @ W.T + U[:, j] @ Win.T + b)
        if cfg['readout'] == 'all': acc.append(h)
        elif cfg['readout'] == 'mean': tot = tot + h
    if cfg['readout'] == 'all': return np.concatenate(acc, 1)
    if cfg['readout'] == 'mean': return np.concatenate([h, tot / U.shape[1]], 1)
    return h

def mlp(sizes):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]): layers += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*layers[:-1])

def hscore(f, g):
    f = f - f.mean(0); g = g - g.mean(0); n = len(f)
    return (f * g).sum(1).mean() - 0.5 * torch.trace((f.T @ f / (n - 1)) @ (g.T @ g / (n - 1)))

def fit(params, loss_fn, n, seed, cfg):
    opt = torch.optim.Adam(params, lr=cfg['lr']); gen = torch.Generator().manual_seed(seed)
    for _ in range(cfg['epochs']):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, cfg['batch']):
            idx = perm[i:i + cfg['batch']]
            if len(idx) < 2: continue
            opt.zero_grad(); loss_fn(idx).backward(); opt.step()

def run_one(S, frac, cond, seed, cfg):
    L = cfg['L']
    X, Y = make_windows(S, L)
    N = len(X)
    if cfg['split'] == 'chrono':
        ntr = int(frac * N); tr = np.arange(ntr); te = np.arange(ntr + L, N)   # gap of L windows avoids overlap
    else:
        p = np.random.default_rng(seed).permutation(N); ntr = int(frac * N); tr, te = p[:ntr], p[ntr:]
    if len(te) > cfg['max_test']: te = np.sort(np.random.default_rng(99).choice(te, cfg['max_test'], replace=False))
    if cfg['scale'] == 'z':
        rows = S[:int(frac * len(S))] if cfg['split'] == 'chrono' else S
        mu, sd = rows.mean(0), rows.std(0) + 1e-8
        X = (X - mu) / sd; Y = (Y - mu) / sd
    R = np.linalg.qr(np.random.default_rng(500 + seed).standard_normal((L, L)))[0]
    Utr, Ute = to_sequence(X[tr], cond, cfg, R), to_sequence(X[te], cond, cfg, R)
    res = reservoir(Utr.shape[2], seed, cfg)
    Htr, Hte = states(Utr, res, cfg), states(Ute, res, cfg)
    if cfg['state_norm']:
        m, s = Htr.mean(0), Htr.std(0) + 1e-6; Htr, Hte = (Htr - m) / s, (Hte - m) / s
    torch.manual_seed(seed)
    T = lambda a: torch.tensor(a, dtype=torch.float32)
    Htr_t, Hte_t, Ytr, Yte = T(Htr), T(Hte), T(Y[tr]), T(Y[te])
    ro = nn.Linear(Htr.shape[1], cfg['k']); g = mlp([Y.shape[1], 16, 32, cfg['k']])
    fit(list(ro.parameters()) + list(g.parameters()), lambda i: -hscore(ro(Htr_t[i]), g(Ytr[i])), len(Htr_t), seed, cfg)
    with torch.no_grad(): Ftr, Fte = ro(Htr_t), ro(Hte_t)
    pr = mlp([cfg['k'], cfg['pred_hidden'], Y.shape[1]])
    fit(pr.parameters(), lambda i: ((pr(Ftr[i]) - Ytr[i]) ** 2).mean(), len(Ftr), seed + 7, cfg)
    with torch.no_grad(): err = ((pr(Fte) - Yte) ** 2).sum().item()
    Yn = Y[te]; return err / ((Yn - Yn.mean(0)) ** 2).sum()

def experiment(names, frac, seeds, cfg, conds=('none', 'random', 'fft')):
    conds = tuple(cfg.get('conds', conds))
    out = {}
    for name in names:
        S = get_series(name, cfg['nch'])
        v = {c: [run_one(S, frac, c, s, cfg) for s in seeds] for c in conds}
        base = np.array(v['none'])
        gains = {c: 100 * (base - np.array(v[c])) / base for c in conds if c != 'none'}
        out[name] = dict(per_seed={c: [float(x) for x in v[c]] for c in conds}, nmse={c: float(np.mean(v[c])) for c in conds},
                         gain={c: (float(gains[c].mean()), float(gains[c].std())) for c in gains})
    return out

if __name__ == '__main__':
    over = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    names = sys.argv[2].split(',') if len(sys.argv) > 2 else ['traffic', 'solar', 'wine_red', 'wine_white']
    frac = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05
    nseed = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    cfg = {**DEFAULT, **over}; t0 = time.time()
    res = experiment(names, frac, range(nseed), cfg)
    line = {'over': over, 'frac': frac, 'seeds': nseed, 'res': res, 'sec': round(time.time() - t0)}
    with open(cfg.get('log', 'replog.jsonl'), 'a') as fh: fh.write(json.dumps(line) + '\n')
    print(json.dumps(over), f'frac={frac}', f'{time.time()-t0:.0f}s')
    for n, r in res.items():
        print(f"  {n:11s} nmse " + ' '.join(f"{c}={x:.3f}" for c, x in r['nmse'].items()) +
              " | gain% " + ' '.join(f"{c}={m:+.0f}±{s:.0f}" for c, (m, s) in r['gain'].items()))
