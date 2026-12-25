import numpy as np
from scipy.stats import chi2
from hms_core import *; from models import *; from ref_solver import Ref,record
class Exp:
    """one record: load P(t) g, sensors H"""
    def __init__(s,L,freqs,ph,amp,g,T,dt,skip,H):
        s.L,s.fr,s.ph,s.amp,s.g,s.T,s.dt,s.skip,s.H=L,np.array(freqs),np.array(ph),amp,np.array(g,float),T,dt,skip,list(H); s.N=int(T/dt)//skip*skip; s.P=amp*multisine(s.fr,s.ph,dt,s.N); s.ts=np.arange(0,s.N+1,skip)*dt
    def load(s,t):
        r=min(1,t/(.05*s.N*s.dt)); return s.amp*r**3*(10-15*r+6*r*r)*np.sin(t*s.fr+s.ph).sum()/np.sqrt(len(s.fr)/2)*s.g
    def data(s,th,c,noise,rng):
        EA=th[:s.L.m]; R=Ref(s.L.X,s.L.bars,s.L.free,s.L.M[::s.L.d],c,EA,EA/th[s.L.m:]); A,U=record(R,s.load,s.ts); y=A[:,s.H]; sig=noise*np.sqrt((y**2).mean(0)); return y+sig*rng.normal(size=y.shape),sig,U
class Model:
    """theta(z)=th0+D z; z=(relative EA, self-stress coordinates / unit, relative damping)"""
    def __init__(s,L,EA0,e0,f0): s.L=L; s.Da,s.Db=L.params(EA0,e0); s.p=s.Da.shape[1]; s.th0=np.r_[EA0,EA0/L.l0]; s.f0=f0; s.D=np.vstack([s.Da,s.Db]); s.t0=np.linalg.lstsq(L.A,-0*f0+f0,rcond=None)[0]; s.th0=s.th0+np.r_[np.zeros(L.m),s.t0/L.l0]
    def th(s,z): return s.th0+s.D@z
    def pred(s,E,z): Y,J,pk=s.L.sim(s.th(z),s.Da,s.Db,E.P,E.g,E.dt,E.skip,E.H,c=s.L.c*(1+z[-1]),f0=s.f0,cp=s.p-1); J[:,:,-1]*=s.L.c; return Y,J
def lm(fun,z0,maxit=60,rc=1e-9):
    """Levenberg-Marquardt with column scaling; steps have no component in numerically null directions"""
    z=z0.copy(); lam=1e-3; r,J=fun(z); C=r@r; ne=1
    for it in range(maxit):
        U,sv,V=np.linalg.svd(J,full_matrices=False); k=sv>rc*sv[0]; ok=False
        for _ in range(12):
            st=-(V[k].T*(sv[k]/(sv[k]**2+lam*sv[0]**2*1e-4)))@(U[:,k].T@r); r2,J2=fun(z+st); ne+=1; C2=r2@r2 if np.isfinite(r2).all() else np.inf
            if C2<C: ok=True;break
            lam=max(lam*8,1e-12)
        if not ok: break
        dC=C-C2; z,r,J,C=z+st,r2,J2,C2; lam/=6
        if dC<1e-7*C: break
    return z,r,J,C,ne
def fit(M,E,y,sig,z0,gauges=None):
    def fun(z):
        with np.errstate(all='ignore'):
            if (M.th(z)<=0).any(): return np.array([np.inf]),None
            Y,J=M.pred(E,z); r=((Y-y)/sig).ravel(); J=(J/sig[None,:,None]).reshape(-1,M.p)
            if gauges: gs,ty,ts=gauges; T=(M.D[M.L.m:]*M.L.l0[:,None]-M.D[:M.L.m]); th=M.th(z); t=th[M.L.m:]*M.L.l0-th[:M.L.m]; r=np.r_[r,(t[gs]-ty)/ts]; J=np.vstack([J,T[gs]/ts])
            return r,J
    return lm(fun,z0)
def conf(M,J,level=.95,rc=1e-9):
    U,sv,V=np.linalg.svd(J,full_matrices=False); k=sv>rc*sv[0]; B=(V[k].T/sv[k])*np.sqrt(chi2.ppf(level,k.sum())); return M.D@B,B,int(k.sum())
