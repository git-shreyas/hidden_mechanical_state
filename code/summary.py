import json,glob,sys,numpy as np
from collections import defaultdict
a,b=int(sys.argv[1]),int(sys.argv[2]); P=lambda x:'med %.3g [%.3g, %.3g]'%(np.nanmedian(x),np.nanmin(x),np.nanmax(x)) if np.isfinite(x).any() else 'none'
def load(j): return [r for s in range(a,b+1) if glob.glob(f'results/raw/{j}_{s}.json') for r in json.load(open(f'results/raw/{j}_{s}.json'))]
def grp(R,*k):
    d=defaultdict(list); [d[tuple(r[q] for q in k)].append(r) for r in R]; return d
c=lambda R,k:np.array([np.nan if r[k] is None else r[k] for r in R],float)
for k,R in grp(load('N4'),'layout','noise').items(): x=c(R,'cert')/c(R,'lc'); print('N4',k,len(R),'cover',int(c(R,'inside').sum()),'issued',int(np.isfinite(x).sum()),'false',int((x>1).sum()),'cert/true',P(x),'| EA err',P(c(R,'err_EA')),'| Kyy err',P(abs(c(R,'err_Kyy'))),'| est lc/true',P(c(R,'lc_hat')/c(R,'lc')),'| cost',P(c(R,'cost')),set(r['msg'] for r in R))
for k,R in grp(load('N3'),'case').items(): x=c(R,'cert')/c(R,'event'); print('N3',k,len(R),'rank',set(r['rank'] for r in R),'issued',int(np.isfinite(x).sum()),'false',int((x>1).sum()),'cert/event',P(x),'| event',P(c(R,'event')),'stab',P(c(R,'stab')),'| bilateral',P(c(R,'cert_bilateral')),'| EA',P(c(R,'err_EA')),'| t',P(c(R,'err_t')),'min guy',P(c(R,'min_guy')),set(r['msg'] for r in R))
for k,R in grp(load('EST'),'method').items():
    o=grp(R,'seed'); best=[min(v,key=lambda r:r['cost']) for v in o.values()]; print('EST',k[0],'runs',len(R),'cost<1.1',int((c(R,'cost')<1.1).sum()),'best of starts: cost',P(c(best,'cost')),'| K err',P(c(best,'err_K')),'| t visible',P(c(best,'err_t_visible')),'| t hidden',P(c(best,'err_t_hidden')),'| time',P(c(R,'time')))
for r in load('AMO')[:20]: print('AMO',r['seed'],np.round(r['R2_EA'],3),np.round(r['R2_selfstress'],3))
