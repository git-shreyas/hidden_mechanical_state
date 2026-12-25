import numpy as np
from hms_core import *; from ref_solver import Ref
rng=np.random.default_rng(0)
L=Lat([[0,0],[-1,-.3],[1,-.4],[.2,-1],[1.1,.9],[1,.2]],[(0,1),(0,2),(0,3),(0,5),(5,2),(5,4),(5,3)],[0,5],1.,.1); EA=rng.uniform(.8,1.2,7); t=L.S@rng.normal(size=L.S.shape[1])*.02; th=np.r_[EA,(EA+t)/L.l0]
Da,Db=L.params(EA,.02); dt=.02;N=1000; fr=np.array([1.,1.7,2.3]);ph=np.array([0,1,2.]); P=multisine(fr,ph,dt,N); g=np.array([.1,.2,-.1,.05]); H=[0,1,2,3]; cp=Da.shape[1]-1
Y,D,pk=L.sim(th,Da,Db,P,g,dt,1,H,cp=cp); h=1e-5
f0=L.G(np.zeros(4))@th
for q in(0,7,cp):
    f=lambda s:L.sim(th+s*np.r_[Da[:,q],Db[:,q]],Da,Db,P,g,dt,1,H,c=L.c+(s if q==cp else 0),f0=f0 if q!=cp else None)[0]
    fd=(f(h)-f(-h))/(2*h); print('fd check',q,np.linalg.norm(fd-D[:,:,q])/np.linalg.norm(fd))
for ddt in(.02,.01,.005):
    R=Ref(L.X,L.bars,[0,5],1.,.1,EA,EA/th[7:]); T=np.arange(2*N+1)*dt/2; U,A,_=R.newmark(lambda s:np.interp(s,T,P)*g,10,ddt,int(round(.02/ddt))); print('ref vs core',ddt,np.linalg.norm(A-Y[:len(A)])/np.linalg.norm(A))
