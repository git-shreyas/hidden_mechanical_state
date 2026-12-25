"""Collect all raw JSON results into CSV and MAT files"""
import json,glob,csv,re,numpy as np
from scipy.io import savemat
D={}
for j in('N4','N3','EST','AMO','AMN4','AMN3'):
    R=[r for s in range(1,21) for r in json.load(open(f'results/raw/{j}_{s}.json'))]; K=list(R[0]); csv.writer(open(f'results/all_{j}.csv','w')).writerows([K]+[[r.get(k) for k in K] for r in R]); D[j]={k:np.array([np.nan if r.get(k) is None else r.get(k) for r in R],dtype=object if isinstance(R[0][k],str) else float) for k in K}
savemat('results/all_results.mat',D); print({k:len(v['seed']) for k,v in D.items()})
