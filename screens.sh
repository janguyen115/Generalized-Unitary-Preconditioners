#!/bin/sh
# One-factor and follow-up screens of the ESN details that Pitzer et al. leave unstated (5% split, 3 seeds).
for c in '{}' '{"readout":"all"}' '{"readout":"mean"}' '{"act":"tanh"}' '{"fft":"full"}' '{"fft":"stack"}' '{"center":"window"}' '{"split":"random"}' '{"sr":0.99}' '{"sr":0.5}' '{"insc":0.1}' '{"insc":1.0}' '{"leak":0.3}' '{"nres":300}' '{"state_norm":false}' '{"scale":"none"}'; do
  python3 rep.py "$c" traffic,solar,wine_red 0.05 3
done
for c in '{"readout":"all","act":"tanh"}' '{"readout":"all","center":"window"}' '{"readout":"all","fft":"full"}' '{"readout":"all","fft":"stack"}' '{"readout":"all","leak":0.3}' '{"readout":"all","nres":50}' '{"readout":"all","nres":200}' '{"readout":"all","sr":0.99}' '{"readout":"all","insc":1.0}' '{"readout":"all","split":"random"}' \
         '{"readout":"all","leak":0.1}' '{"readout":"all","leak":0.2}' '{"readout":"all","leak":0.5}' '{"readout":"mean","leak":0.3}' '{"readout":"all","leak":0.3,"nres":50}' '{"readout":"all","leak":0.3,"act":"tanh"}' '{"readout":"all","leak":0.3,"fft":"full"}' '{"readout":"all","leak":0.3,"insc":1.0}'; do
  python3 rep.py "$c" traffic,solar,wine_red,wine_white 0.05 3
done
# Input-layout checks (Results, "Input layout"), 5 seeds
python3 rep.py '{"readout":"all","leak":0.2,"conds":["none","fft","fftreal","dct","dctpair","dwt","dwtpair"],"log":"layout.jsonl"}' traffic,solar,etth1,syn_markov,wine_red,syn_periodic,syn_transient,exch_ret 0.05 5
python3 rep.py '{"readout":"all","leak":0.2,"conds":["none","nonepair","randompair","fft","dctpair","dwtpair"],"log":"pair.jsonl"}' traffic,solar,wine_red,etth1,syn_markov,wine_white 0.05 5
