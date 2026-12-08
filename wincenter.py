import numpy as np, sys
from pmetrics import *
paper = {'traffic': (7, 26, .72, .92), 'solar': (2, 19, .55, .86), 'wine_red': (9, 5, .97, .96), 'wine_white': (8, 9, .97, .93)}
for spec in sys.argv[1].split(','):
    name, nch = (spec.split(':') + ['all'])[:2]
    S = load(name)
    if nch != 'all': S = S[:, np.random.default_rng(0).choice(S.shape[1], int(nch), replace=False)]
    Sz = (S - S.mean(0)) / (S.std(0) + 1e-8)
    X, Y = windows(Sz.astype(np.float32), 28, max_n=3000 if S.shape[1] > 200 else 6000)
    out = []
    for mode in ['window-centered', 'global']:
        Xm = X - X.mean(1, keepdims=True) if mode == 'window-centered' else X
        e = freq_energy(Xm, Y)
        e_nz = e[1:] if mode == 'window-centered' else e
        Xf = Xm.reshape(len(Xm), -1)
        hts = []
        for r in (16, 32, 64):
            s = whitened_sv(Xf, Y, r, r); hts.append(f"r{r}:Ht={H(s):.2f},CERt={cer(s)}")
        out.append(f"{mode}: Hf15={H(e):.2f} CERf={cer(e)} | Hf14(noDC)={H(e_nz):.2f} CERf={cer(e_nz)} | " + ' '.join(hts))
    print(spec, 'paper (CERf, CERt, Hf, Ht) =', paper[name], '\n   ' + '\n   '.join(out), flush=True)
