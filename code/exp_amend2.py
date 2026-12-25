"""Amendment 2: taut pair with an assertion, tension-only pair, distance D of Proposition 1"""
import numpy as np, csv
from models import *; import ref_solver as RS; from ref_solver import Ref, record; from ident import Exp
L=N3(); w=L.K@np.array([1.,.6,-.8]); e0=2e-3; th,t=N3_state(L,e0=e0); EA=th[:10]; wt=w*L.l0; wt*=.75*e0/abs(wt[2:]).max(); g=np.array([1,.5,.2,-.7,1,.1]); rows=[]
class TO(Ref):
    """guys (bars 2..9) carry no compression"""
    def fk(s,u,tang=True):
        D=s.D0+s.B@u; l=np.sqrt((D*D).sum(1)); N,k=RS.bar(s.law,s.EA,s.L,l); off=(N<0)&(np.arange(len(N))>1); N=np.where(off,0,N); k=np.where(off,0,k); n=D/l[:,None]; f=np.einsum('ekn,ek->n',s.B,N[:,None]*n)
        if not tang: return f,N
        nn=np.einsum('ei,ej->eij',n,n); H=k[:,None,None]*nn+(N/l)[:,None,None]*(np.eye(s.d)-nn); return f,np.einsum('eia,eij,ejb->ab',s.B,H,s.B,optimize=True)
for nm,cls,a,dt,ev in(('taut',Ref,1.5e-4,.01,4),('taut, tension-only law',TO,1.5e-4,.01,4),('slackening, tension-only law',TO,4e-4,.01,4),('slackening, tension-only law, half step',TO,4e-4,.005,8)):
    r=[cls(L.X,L.bars,[0,1],1.,.05,EA,EA*L.l0/(EA+q)).newmark(lambda s:a*g*(np.sin(.7*s)+np.sin(1.3*s+1)+.5*np.sin(2.9*s))*min(1,s/5),60,dt,ev) for q in(t,t+wt)]
    mn=min(r[0][2][:,2:].min(),r[1][2][:,2:].min()); assert mn>0 or 'slack' in nm; rows.append((nm,a,np.abs(r[0][0]).max(),mn,np.linalg.norm(r[0][1]-r[1][1])/np.linalg.norm(r[0][1])))
    if nm=='taut': np.savez('results/G2_taut_amended.npz',a1=r[0][1],a2=r[1][1],N1=r[0][2],N2=r[1][2])
L=N4(); base=L.Kt(np.zeros(2),N4_state(L,0.))[0,0]; wx,wy=1.45,.029; D=[]
for s in range(1,21):
    ph=np.random.default_rng(s).uniform(0,6.28,4); E=Exp(L,[.8*wx,.8*wx+wy*.95,.97*wx,1.1*wx],ph,6e-4,[1,0],1500,.05,12,[0]); y=[E.data(N4_state(L,q,base),.02,0,np.random.default_rng(0))[0] for q in(-.1,.1)]; D.append(np.linalg.norm(y[0]-y[1])/np.sqrt((y[1]**2).mean()))
from scipy.stats import norm
for nz in(.003,.01,.03): d=np.array(D)/nz; rows.append((f'D at noise {nz}',np.median(d),d.min(),d.max(),.05+2*norm.cdf(np.median(d)/2)-1))
csv.writer(open('results/amend2.csv','w')).writerows(rows); [print(*r) for r in rows]
