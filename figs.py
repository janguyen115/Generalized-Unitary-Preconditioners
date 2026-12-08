import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
import rep
from pmetrics import whitened_sv
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.edgecolor': '#666666', 'axes.labelcolor': '#191919',
                     'xtick.color': '#666666', 'ytick.color': '#666666', 'axes.spines.top': False, 'axes.spines.right': False})
COL = {'none': '#666666', 'fft': '#257de0', 'dctpair': '#f47230', 'dwtpair': '#00b894'}
LAB = {'none': 'Time domain', 'fft': 'DFT', 'dctpair': 'DCT', 'dwtpair': 'DWT'}
MRK = {'none': 'o', 'fft': 's', 'dctpair': '^', 'dwtpair': 'D'}
NAME = {'syn_periodic': 'Syn-Periodic', 'syn_markov': 'Syn-Markov', 'syn_transient': 'Syn-Transient', 'traffic': 'Traffic',
        'solar': 'Solar', 'etth1': 'ETTh1', 'exch_ret': 'Exchange returns', 'wine_red': 'Wine (red)', 'wine_white': 'Wine (white)'}

def retained(name, frac=0.05, L=28):
    """Eq. 11 of Pitzer et al.: cumulative share of sigma^2, per domain, on centred training windows."""
    S = rep.get_series(name, 32); X, Y = rep.make_windows(S, L); n = int(frac * len(X)); X, Y = X[:n], Y[:n]
    mu, sd = S[:int(frac * len(S))].mean(0), S[:int(frac * len(S))].std(0) + 1e-8
    X = (X - mu) / sd; Y = (Y - mu) / sd; X = X - X.mean(1, keepdims=True)
    Yc = Y - Y.mean(0)
    def energy(U):
        Uc = U - U.mean(0); C = np.einsum('njc,nd->jcd', Uc.conj() if np.iscomplexobj(Uc) else Uc, Yc) / len(U)
        return (np.abs(C) ** 2).sum(axis=(1, 2))
    out = {'none': whitened_sv(X.reshape(len(X), -1), Y, 32, 32),
           'fft': energy(np.fft.rfft(X, axis=1, norm='ortho'))[1:],
           'dctpair': energy(np.einsum('jl,nlc->njc', rep.MATS['dct'](L), X))[1:],
           'dwtpair': energy(np.einsum('jl,nlc->njc', rep.MATS['dwt'](L), X))}
    res = {}
    for c, v in out.items():
        v = np.sort(v[v > 1e-12 * v.max()])[::-1]
        v = v ** 2 if c == 'none' else v          # singular values -> energy; transform energies are already squared norms
        res[c] = 100 * np.cumsum(v) / v.sum()
    return res

def fig2(names):
    rows = [json.loads(l) for l in open('ksweep.jsonl')]
    fig, axes = plt.subplots(2, len(names), figsize=(7.16, 3.9), sharex=True, gridspec_kw={'height_ratios': [1.25, 1]})
    for j, name in enumerate(names):
        R = sorted([r for r in rows if r['name'] == name], key=lambda r: r['k']); ks = [r['k'] for r in R]
        ax = axes[0, j]
        for c in ['none', 'fft', 'dctpair', 'dwtpair']:
            A = np.array([r['nmse'][c] for r in R])           # (k, seeds)
            for s in range(A.shape[1]): ax.plot(ks, A[:, s], color=COL[c], lw=0.6, alpha=0.18)
            ax.plot(ks, A.mean(1), color=COL[c], lw=1.6, marker=MRK[c], ms=3.2, label=LAB[c])
        ax.set_title(NAME[name], fontsize=8.5, color='#191919')
        ax.grid(axis='y', color='#e5e5e5', lw=0.6); ax.set_axisbelow(True)
        if j == 0: ax.set_ylabel('Test NMSE (5% split)')
        ax2 = axes[1, j]; ret = retained(name)
        for c in ['none', 'fft', 'dctpair', 'dwtpair']:
            r = ret[c]; kk = np.arange(1, len(r) + 1); m = kk <= 9
            ax2.plot(kk[m], r[m], color=COL[c], lw=1.4, marker=MRK[c], ms=3)
            k95 = int(np.searchsorted(r, 95) + 1)
            if k95 <= 9: ax2.plot([k95], [r[k95 - 1]], marker=MRK[c], ms=7, mfc='none', mec=COL[c], mew=1.2)
        ax2.axhline(95, color='#999999', lw=0.7, ls='--'); ax2.set_ylim(0, 102)
        ax2.grid(axis='y', color='#e5e5e5', lw=0.6); ax2.set_axisbelow(True); ax2.set_xlabel('Latent dimension k')
        if j == 0: ax2.set_ylabel('Retained energy (%)')
        ax2.set_xticks(range(2, 10)) if False else ax2.set_xticks([1, 3, 5, 7, 9])
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=4, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, 1.0))
    for ax in axes.flat: ax.set_xlim(0.6, 9.4)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig('fig_ksweep.pdf'); fig.savefig('fig_ksweep.png', dpi=200)

def fig1():
    rows = {}
    for l in open('final.jsonl'):
        d = json.loads(l)
        for n, r in d['res'].items(): rows[(n, d['frac'])] = r['per_seed']
    met = json.load(open('p4metrics_0.05.json'))
    def gain(n, c, f=0.05):
        ps = rows[(n, f)]; g = 100 * (np.array(ps['none']) - np.array(ps[c])) / np.array(ps['none'])
        return g.mean(), stats.t.ppf(.975, len(g) - 1) * g.std(ddof=1) / np.sqrt(len(g))
    names = list(NAME)
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.5), sharey=False)
    panels = [('(a) DFT', [('fft', 'fft')]), ('(b) Random rotation (control)', [('randompair', 'fft')]),
              ('(c) DFT, DCT and DWT', [('fft', 'fft'), ('dctpair', 'dct'), ('dwtpair', 'dwt')])]
    fit_handles = []
    for ax, (title, specs) in zip(axes, panels):
        X, Yv = [], []
        for cond, key in specs:
            for n in names:
                er = met[n]['H_' + key] / met[n]['Ht_paper']; g, h = gain(n, cond); X.append(er); Yv.append(g)
                col = '#666666' if cond == 'randompair' else COL[cond]; mk = 'o' if cond == 'randompair' else MRK[cond]
                ax.errorbar(er, g, yerr=h, fmt=mk, color=col, ms=4, elinewidth=0.8, capsize=1.5,
                            label=(LAB.get(cond, 'Random') if n == names[0] else None))
        r, p = stats.pearsonr(X, Yv)
        b = np.polyfit(X, Yv, 1); xx = np.linspace(min(X), max(X), 50); ax.plot(xx, np.polyval(b, xx), color='#191919', lw=0.8)
        ax.axhline(0, color='#999999', lw=0.7, ls='--'); ax.grid(color='#eeeeee', lw=0.5); ax.set_axisbelow(True)
        ax.set_title(title, fontsize=8, color='#191919'); ax.set_xlabel('Entropy ratio')
        ax.text(0.04, 0.05, f'r = {r:.2f}, ' + ('p < 0.001' if p < 0.001 else f'p = {p:.3f}'), transform=ax.transAxes, fontsize=7, color='#191919')
        ax.set_ylim(-150, 100)
    axes[0].set_ylabel('NMSE improvement (%)')
    for n, lab in [('wine_red', 'Wine (red)'), ('syn_markov', 'Syn-Markov'), ('traffic', 'Traffic')]:
        er = met[n]['H_fft'] / met[n]['Ht_paper']; g, _ = gain(n, 'fft')
        axes[0].annotate(lab, (er, g), xytext=(4, 2), textcoords='offset points', fontsize=6.3, color='#666666')
    axes[2].legend(fontsize=6.5, frameon=False, loc='upper right')
    fig.tight_layout(); fig.savefig('fig_er_gain.pdf'); fig.savefig('fig_er_gain.png', dpi=200)
    return {(n): gain(n, 'fft') for n in names}

if __name__ == '__main__':
    import sys
    if 'fig1' in sys.argv: print(fig1())
    if 'fig2' in sys.argv: fig2(['solar', 'traffic', 'etth1', 'syn_markov'])
