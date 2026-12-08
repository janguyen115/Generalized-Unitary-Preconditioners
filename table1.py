import numpy as np, itertools, sys
from pmetrics import *
paper = {'traffic': (7, 26, .72, .92), 'solar': (2, 19, .55, .86), 'wine_red': (9, 5, .97, .96), 'wine_white': (8, 9, .97, .93)}
for name in sys.argv[1].split(','):
    S = load(name)
    for scale in ['z', 'raw']:
        Sz = (S - S.mean(0)) / (S.std(0) + 1e-8) if scale == 'z' else S
        X, Y = windows(Sz, 28, max_n=6000)
        e15 = freq_energy(X, Y); e28 = freq_energy(X, Y, True)
        out = [f"Hf15={H(e15):.2f} CERf15={cer(e15)} Hf28={H(e28):.2f} CERf28={cer(e28)}"]
        Xf = X.reshape(len(X), -1)
        for rx, ry in [(0.95, 0.95), (0.99, 0.99), (16, 16), (32, 32), (64, 64)]:
            s = whitened_sv(Xf, Y, rx, ry)
            out.append(f"r={rx},{ry}: n={len(s)} Ht={H(s):.2f} Ht2={H(s**2):.2f} CERt={cer(s)}")
        print(name, scale, 'paper CERf,CERt,Hf,Ht =', paper[name], '\n   ' + '\n   '.join(out), flush=True)
