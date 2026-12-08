#!/bin/sh
# Reproduces every result in the paper, in order. Run from this folder with the data files in ./data.
# Approximate single-core times in brackets; two processes can run in parallel.
set -e
C='{"readout":"all","leak":0.2}'
CF='{"readout":"all","leak":0.2,"conds":["none","randompair","fft","dctpair","dwtpair"],"log":"final.jsonl"}'

# 1. Table I metrics of Pitzer et al. (Results, "Reproducing Pitzer et al.")            [~10 min]
python3 wincenter.py wine_red,wine_white,solar,traffic:64

# 2. Screen of unstated ESN settings (the 34 settings; see screens.sh)                  [~25 min]
sh screens.sh

# 3. Replication table (Table "tab:rep"): 32-channel, 10 seeds, 5% split                [~3 min]
python3 rep.py "$C" traffic,solar,wine_red,wine_white 0.05 10
#    95% split, 3 seeds                                                                  [~15 min]
python3 rep.py "$C" traffic,solar,wine_red,wine_white 0.95 3
#    all channels, with and without early stopping, 5% and 95%, 5 seeds                  [~60 min]
python3 rep2.py '{"log":"full.jsonl"}' traffic,solar 0.05,0.95 5
python3 rep2.py '{"log":"full.jsonl","es":true}' traffic,solar 0.05,0.95 5

# 4. Pre-training predictions (Table "tab:data"), computed before any training            [~2 min]
FRAC=0.05 python3 p4metrics.py
FRAC=0.3  python3 p4metrics.py

# 5. Main comparison (Table "tab:nmse"): 9 datasets, 5 conditions                        [~30 min]
python3 rep.py "$CF" traffic,solar,wine_red,wine_white,etth1,exch_ret,syn_periodic,syn_markov,syn_transient 0.05 10
python3 rep.py "$CF" traffic,solar,wine_red,wine_white,etth1,exch_ret,syn_periodic,syn_markov,syn_transient 0.3 5

# 6. Paired analysis: significance counts, selection outcomes, correlations
python3 final_analysis.py

# 7. Latent dimension sweep (Fig. "fig:ksweep")                                          [~10 min]
python3 ksweep.py solar,traffic,etth1,syn_markov

# 8. Figures (fig_er_gain.pdf, fig_ksweep.pdf)
python3 figs.py fig1 fig2
