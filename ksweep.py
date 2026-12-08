import json, sys, time, numpy as np
sys.argv, names = ['x'], sys.argv[1].split(',')
import rep
cfg = {**rep.DEFAULT, 'readout': 'all', 'leak': 0.2}
out = open('ksweep.jsonl', 'a')
for name in names:
    S = rep.get_series(name, 32)
    for k in range(2, 10):
        t0 = time.time(); c = {**cfg, 'k': k}
        v = {cond: [float(rep.run_one(S, 0.05, cond, s, c)) for s in range(5)] for cond in ['none', 'fft', 'dctpair', 'dwtpair']}
        out.write(json.dumps({'name': name, 'k': k, 'nmse': v}) + '\n'); out.flush()
        print(name, k, {a: round(np.mean(b), 3) for a, b in v.items()}, f'{time.time()-t0:.0f}s', flush=True)
