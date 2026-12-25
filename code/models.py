import numpy as np
from hms_core import *
def N2():
    X=[[0,0],[0,1.],[1,0],[1,1.1],[2,0],[2,.95],[3,0],[3,1.05]]; b=[]
    for k in range(3): i=2*k; b+=[(i,i+2),(i+1,i+3),(i,i+3),(i+1,i+2),(i+2,i+3)]
    return Lat(X,b,range(2,8),1.,.04)
def N3(): return Lat([[0.05,0,1.],[0,.04,2.],[0,0,0],[1,1,0],[-1,1,0],[-1,-1,0],[1,-1,0]],[(0,2),(0,1)]+[(0,k) for k in range(3,7)]+[(1,k) for k in range(3,7)],[0,1],1.,.05)
def N3_state(L,rng=None,e0=2e-3):
    EA=np.r_[5,5,np.ones(8)]; t=np.r_[0,0,np.full(8,e0)]
    if rng is not None: EA=EA*(1+.1*rng.uniform(-1,1,10)); t[2:]*=1+.3*rng.uniform(-1,1,8)
    t[:2]=np.linalg.lstsq(L.A[:,:2],-L.A@t,rcond=None)[0]; return np.r_[EA,(EA+t)/L.l0],t
H4,R4=.02,.05
def N4(): return Lat([[0,0],[-1,-H4],[1,-H4],[-1,H4],[1,H4]],[(0,1),(0,2),(0,3),(0,4)],[0],1.,.02)
def N4_state(L,tH,base=None,EA=None):
    EA=np.array([1,1,R4,R4]) if EA is None else EA; t=np.full(4,tH*H4*H4)
    if base:
        for _ in range(40): EA=EA*base/L.Kt(np.zeros(2),np.r_[EA,(EA+t)/L.l0])[0,0]
    return np.r_[EA,(EA+t)/L.l0]
def N1g(c=.05): return Lat([[0,0,2],[1,1,0],[-1,1,0],[-1,-1,0],[1,-1,0],[0,0,0]],[(0,k) for k in range(1,6)],[0],1.,c)
def N5(np_=6):
    X=[];b=[]
    for k in range(np_+1): w=1.-.12*k; X+=[[w,w,k*1.2],[-w,w,k*1.2],[-w,-w,k*1.2],[w,-w,k*1.2]]
    for k in range(np_):
        i=4*k
        for q in range(4): b+=[(i+q,i+4+q),(i+q,i+4+(q+1)%4),(i+(q+1)%4,i+4+q),(i+4+q,i+4+(q+1)%4)]
        b+=[(i+4,i+6)]
    X=np.array(X)+1e-2*np.random.default_rng(0).normal(size=(len(X),3)); return Lat(X,b,range(4,4*np_+4),1.,.05)
