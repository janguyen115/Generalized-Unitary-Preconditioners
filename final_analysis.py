import json, numpy as np
from scipy import stats
ORDER = ['syn_periodic', 'syn_markov', 'syn_transient', 'traffic', 'etth1', 'exch_ret', 'wine_red', 'wine_white']
ORDER = ['syn_periodic', 'syn_markov', 'syn_transient', 'traffic', 'solar', 'etth1', 'exch_ret', 'wine_red', 'wine_white']
NAME = {'syn_periodic': 'Syn-Periodic', 'syn_markov': 'Syn-Markov', 'syn_transient': 'Syn-Transient', 'traffic': 'Traffic',
        'solar': 'Solar', 'etth1': 'ETTh1', 'exch_ret': 'Exchange returns', 'wine_red': 'Wine (red)', 'wine_white': 'Wine (white)'}
CMAP = {'I': 'none', 'DFT': 'fft', 'DCT': 'dctpair', 'DWT': 'dwtpair'}
res = {}
for line in open('final.jsonl'):
    d = json.loads(line)
    for n, r in d['res'].items(): res[(n, d['frac'])] = r['per_seed']
met = {f: json.load(open(f'p4metrics_{f}.json')) for f in (0.05, 0.3)}
def predict(n, f):
    m = met[f][n]; er = {t: m['H_' + t.lower().replace('dft', 'fft')] / m['Ht_paper'] for t in ['DFT', 'DCT', 'DWT']}
    er = {'DFT': m['H_fft'] / m['Ht_paper'], 'DCT': m['H_dct'] / m['Ht_paper'], 'DWT': m['H_dwt'] / m['Ht_paper']}
    if min(er.values()) >= 1: return 'I', er
    mn = min(er.values()); return [t for t in ['DWT', 'DCT', 'DFT'] if er[t] <= mn][0], er
def ci(x): x = np.asarray(x); return x.mean(), stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
rows, pts, counts = [], [], {'better': 0, 'tied': 0, 'worse': 0}
outc = {}
for f in (0.05, 0.3):
    for n in ORDER:
        ps = {k: np.array(v) for k, v in res[(n, f)].items()}
        means = {t: ps[CMAP[t]].mean() for t in CMAP}
        best = min(means, key=means.get); pred, er = predict(n, f)
        if pred == best: oc = 'match'
        else:
            dm, dh = ci(ps[CMAP[pred]] - ps[CMAP[best]]); oc = 'tied' if dm - dh <= 0 else 'worse'
        outc[(n, f)] = oc
        for t in ['DFT', 'DCT', 'DWT']:
            d = ps['none'] - ps[CMAP[t]]; dm, dh = ci(d)
            counts['better' if dm - dh > 0 else 'worse' if dm + dh < 0 else 'tied'] += 1
            pts.append((f, n, t, er[t], 100 * d.mean() / ps['none'].mean()))
        rg = 100 * (ps['none'] - ps['randompair']).mean() / ps['none'].mean()
        rows.append((n, f, {t: ci(ps[CMAP[t]]) for t in CMAP}, ci(ps['randompair']), best, pred, oc, er, rg))
        print(f"{NAME[n]:17s} {f:.2f} " + ' '.join(f"{t}={ci(ps[CMAP[t]])[0]:.3f}" for t in CMAP) + f" R={ci(ps['randompair'])[0]:.3f} best={best} pred={pred} {oc} | ER " + ' '.join(f"{t}={v:.2f}" for t, v in er.items()) + f" | rand gain {rg:+.0f}%")
print(counts, {k: sum(1 for v in outc.values() if v == k) for k in ('match', 'tied', 'worse')})
for f in (0.05, 0.3, None):
    P = [p for p in pts if f is None or p[0] == f]; x = [p[3] for p in P]; y = [p[4] for p in P]
    r, pv = stats.pearsonr(x, y); rs, ps_ = stats.spearmanr(x, y)
    print(f"split {f}: n={len(P)} r={r:.2f} p={pv:.3f} rho={rs:.2f} p={ps_:.3f}")
json.dump({'rows': [(n, f, {t: list(v) for t, v in m.items()}, list(rr), b, p, o, er, rg) for n, f, m, rr, b, p, o, er, rg in rows],
           'counts': counts}, open('final_summary.json', 'w'), default=float)
