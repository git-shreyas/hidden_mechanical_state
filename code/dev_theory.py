"""Development: steel-range blind node; rigid-attachment offset; general bar law slopes."""
import numpy as np, sys
from hms_core import *; from ref_solver import Ref
def blind(H=.02,r=.05,tH=.1,base=None):
    L=Lat([[0,0],[-1,-H],[1,-H],[-1,H],[1,H]],[(0,1),(0,2),(0,3),(0,4)],[0],1.,.05); t=np.full(4,tH*H*H); EA=np.array([1,1,r,r])
    for _ in range(40):
        k=L.Kt(np.zeros(2),np.r_[EA,(EA+t)/L.l0])[0,0]; base=base or k; EA=EA*base/k
    return L,np.r_[EA,(EA+t)/L.l0],base
if __name__=='__main__':
  if sys.argv[1]=='blind':
    b=None
    for tH in(.1,.05,0,-.05,-.1):
        L,th,b=blind(tH=tH,base=b); EA=th[:4]; R=Ref(L.X,L.bars,[0],1.,.05,EA,EA/th[4:]); lc,u=R.path(np.array([0,-1.]),1e-7,1e-4,jump=.1*.02); N=R.fk(u,False)[1]
        K=L.Kt(np.zeros(2),th); print(f"t={tH}H^2 strain0 {((th[4:]*L.l0-EA)/EA).round(6)} Kxx {K[0,0]:.12f} Kyy {K[1,1]:.4e} lc {lc:.4e} strain at lc {(N/EA).round(6)}")
  if sys.argv[1]=='offset':
    # square mast head of half-width s, braced ring, guys from separate corners to anchors
    for s in(0,.01,.02,.05,.1,.2):
        A=[[1,1,0],[-1,1,0],[-1,-1,0],[1,-1,0]]
        if s==0: L=Lat([[0,0,2],*A,[0,0,0.]],[(0,k) for k in range(1,6)],[0],1.,.05); g=np.array([1,.7,.3]); w=np.array([1,-1,1,-1,0.]); EA=np.array([1,1,1,1,5.]); H=[0,1]
        else:
            C=[[s,s,2],[-s,s,2],[-s,-s,2],[s,-s,2.]]; Bt=[[s,s,1.6],[-s,s,1.6],[-s,-s,1.6],[s,-s,1.6]]
            bars=[(k,8+k) for k in range(4)]+[(k,k+4) for k in range(4)]+[(k,(k+1)%4) for k in range(4)]+[(0,2),(1,3)]+[(4+k,4+(k+1)%4) for k in range(4)]+[(4,6)]+[(k,4+(k+1)%4) for k in range(4)]+[(4+(k+1)%4,k%4) for k in range(0)]+[(4+k,12) for k in range(4)]+[(k,12) for k in range(4)]
            L=Lat(C+Bt+A+[[0,0,0.]],bars,range(8),.125,.05); EA=np.full(L.m,2.); EA[:4]=1.; g=np.tile([1,.7,.3],8)/8; H=[0,1]; w=np.zeros(L.m)
        e0=1e-3; t=np.zeros(L.m); t[:4]=e0; rest=[k for k in range(L.m) if k>3]
        t[rest]=np.linalg.lstsq(L.A[:,rest],-L.A@t,rcond=None)[0]; dt_=np.zeros(L.m); dt_[:4]=.75*e0*np.array([1,-1,1,-1]); dt_[rest]=np.linalg.lstsq(L.A[:,rest],-L.A@dt_,rcond=None)[0]
        res=abs(L.A@dt_).max(); th=np.r_[EA,(EA+t)/L.l0]; w2=np.linalg.eigvalsh(L.Kt(np.zeros(L.n),th)/L.M[0]); wn=np.sqrt(np.abs(w2))
        Da=np.zeros((L.m,1)); Db=(dt_/L.l0)[:,None]; Da=np.hstack([Da,np.diag(EA)]); Db=np.hstack([Db,np.diag(EA/L.l0)])
        dt=.8/wn[-1]; N=min(int(40/dt),40000); P=multisine(np.linspace(.5,2.5,12)*wn[0],np.arange(12)**2*1.,dt,N); Y,D,pk=L.sim(th,Da,Db,2e-3*P,g,dt,4,H); D=D.reshape(-1,1+L.m); y0=np.linalg.norm(Y)
        d=D[:,0]; pr=d-D[:,1:]@np.linalg.lstsq(D[:,1:],d,rcond=1e-9)[0]
        print(f"s={s} dimK={L.K.shape[1]} min eig {w2[0]:.3g} equil resid {res:.1e} peak {pk:.2e} sens to 75% pattern {np.linalg.norm(d)/y0:.2e} after EA freedom {np.linalg.norm(pr)/y0:.2e}; 1% EA of guy 1 {.01*np.linalg.norm(D[:,1])/y0:.2e}")
