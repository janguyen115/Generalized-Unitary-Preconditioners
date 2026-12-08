"""Memory-efficient replication harness: streamed windows, float32, optional early stopping on a validation slice."""
import numpy as np, torch, torch.nn as nn, json, sys, time, copy
import rep   # reuse get_series, reservoir, mlp, hscore
torch.set_num_threads(1)
CFG = dict(L=28, nres=100, sr=0.9, insc=0.5, leak=0.2, density=0.1, act='relu', readout='all', k=8, lr=5e-3,
           epochs=50, batch=128, max_test=4000, nch=0, es=False, val_frac=0.2, chunk=512)

def seq(Xc, cond, R):
    if cond == 'none': return Xc
    if cond == 'random': return np.einsum('jl,nlc->njc', R, Xc)
    if cond == 'fft':
        F = np.fft.rfft(Xc, axis=1, norm='ortho'); return np.concatenate([F.real, F.imag], 2).astype(np.float32)

def states_stream(S, starts, cond, R, res, cfg):
    W, Win, b = [a.astype(np.float32) for a in res]; a = cfg['leak']; L = cfg['L']; out = []
    for i in range(0, len(starts), cfg['chunk']):
        st = starts[i:i + cfg['chunk']]
        U = seq(S[st[:, None] + np.arange(L)[None, :]], cond, R)
        h = np.zeros((len(st), W.shape[0]), np.float32); acc = []
        for j in range(U.shape[1]):
            h = (1 - a) * h + a * np.maximum(h @ W.T + U[:, j] @ Win.T + b, 0); acc.append(h)
        out.append(np.concatenate(acc, 1))
    return np.concatenate(out, 0)

def fit(params, loss_fn, n, seed, cfg, val_fn=None, modules=()):
    opt = torch.optim.Adam(params, lr=cfg['lr']); gen = torch.Generator().manual_seed(seed)
    best, best_state = np.inf, None
    for _ in range(cfg['epochs']):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, cfg['batch']):
            idx = perm[i:i + cfg['batch']]
            if len(idx) < 2: continue
            opt.zero_grad(); loss_fn(idx).backward(); opt.step()
        if val_fn is not None:
            with torch.no_grad(): v = val_fn()
            if v < best: best, best_state = v, [copy.deepcopy(m.state_dict()) for m in modules]
    if best_state is not None:
        for m, s in zip(modules, best_state): m.load_state_dict(s)

def run_one(S, frac, cond, seed, cfg):
    L = cfg['L']; N = len(S) - L; ntr = int(frac * N)
    tr = np.arange(ntr); te = np.arange(ntr + L, N)
    if len(te) > cfg['max_test']: te = np.sort(np.random.default_rng(99).choice(te, cfg['max_test'], replace=False))
    rows = S[:int(frac * len(S))]; mu, sd = rows.mean(0), rows.std(0) + 1e-8
    Sz = ((S - mu) / sd).astype(np.float32)
    if cfg['es']:
        nv = max(int(cfg['val_frac'] * ntr), 8); va = tr[-nv:]; tr = tr[:-nv - L]
    R = np.linalg.qr(np.random.default_rng(500 + seed).standard_normal((L, L)))[0].astype(np.float32)
    din = Sz.shape[1] * (2 if cond == 'fft' else 1)
    res = rep.reservoir(din, seed, {**rep.DEFAULT, **cfg})
    st = lambda ix: states_stream(Sz, ix, cond, R, res, cfg)
    Htr, Hte = st(tr), st(te); m, s = Htr.mean(0), Htr.std(0) + 1e-6
    T = lambda a: torch.tensor((a - m) / s, dtype=torch.float32)
    Htr_t, Hte_t = T(Htr), T(Hte); del Htr, Hte
    Y = lambda ix: torch.tensor(Sz[ix + L], dtype=torch.float32)
    Ytr, Yte = Y(tr), Y(te)
    if cfg['es']: Hva_t, Yva = T(st(va)), Y(va)
    torch.manual_seed(seed)
    ro = nn.Linear(Htr_t.shape[1], cfg['k']); g = rep.mlp([Sz.shape[1], 16, 32, cfg['k']])
    fit(list(ro.parameters()) + list(g.parameters()), lambda i: -rep.hscore(ro(Htr_t[i]), g(Ytr[i])), len(Htr_t), seed, cfg,
        (lambda: -rep.hscore(ro(Hva_t), g(Yva)).item()) if cfg['es'] else None, (ro, g))
    with torch.no_grad():
        Ftr, Fte = ro(Htr_t), ro(Hte_t); Fva = ro(Hva_t) if cfg['es'] else None
    pr = rep.mlp([cfg['k'], 32, Sz.shape[1]])
    fit(pr.parameters(), lambda i: ((pr(Ftr[i]) - Ytr[i]) ** 2).mean(), len(Ftr), seed + 7, cfg,
        (lambda: ((pr(Fva) - Yva) ** 2).mean().item()) if cfg['es'] else None, (pr,))
    with torch.no_grad(): err = ((pr(Fte) - Yte) ** 2).sum().item()
    Yn = Yte.numpy(); return err / ((Yn - Yn.mean(0)) ** 2).sum()

if __name__ == '__main__':
    over = json.loads(sys.argv[1]); names = sys.argv[2].split(','); fracs = [float(f) for f in sys.argv[3].split(',')]
    nseed = int(sys.argv[4]); cfg = {**CFG, **over}; log = cfg.get('log', 'rep2.jsonl')
    for name in names:
        S = rep.get_series(name, cfg['nch']).astype(np.float32)
        for frac in fracs:
            t0 = time.time(); v = {c: [] for c in ('none', 'random', 'fft')}
            for seed in range(nseed):
                for c in v: v[c].append(run_one(S, frac, c, seed, cfg))
            b = np.array(v['none']); g = {c: 100 * (b - np.array(v[c])) / b for c in ('random', 'fft')}
            line = dict(over=over, name=name, d=S.shape[1], frac=frac, nmse={c: [float(x) for x in v[c]] for c in v}, sec=round(time.time() - t0))
            open(log, 'a').write(json.dumps(line) + '\n')
            print(f"{name}(d={S.shape[1]}) frac={frac} es={cfg['es']} nmse " + ' '.join(f"{c}={np.mean(x):.3f}" for c, x in v.items()) +
                  " | gain% " + ' '.join(f"{c}={x.mean():+.0f}±{x.std():.0f}" for c, x in g.items()) + f" [{time.time()-t0:.0f}s]", flush=True)
