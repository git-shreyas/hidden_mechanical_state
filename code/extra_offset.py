"""Outside the gates: guys attached to separate corners of a stiff mast head of half-width s. dim K = 0 for s > 0; how visible is the K pattern?"""
import numpy as np,csv
from hms_core import *
rows=[]
A=[[1,1,0],[-1,1,0],[-1,-1,0],[1,-1,0]]
for s in(0,.01,.02,.05,.1,.2):
    if s==0: L=Lat([[0,0,2],*A,[0,0,0.]],[(0,k) for k in range(1,6)],[0],1.,.05); g=np.array([1,.7,.3]); EA=np.array([1,1,1,1,5.])
    else:
        C=[[s,s,2],[-s,s,2],[-s,-s,2],[s,-s,2.]]; Bt=[[s,s,1.6],[-s,s,1.6],[-s,-s,1.6],[s,-s,1.6]]
        bars=[(k,8+k) for k in range(4)]+[(k,k+4) for k in range(4)]+[(k,(k+1)%4) for k in range(4)]+[(0,2),(1,3)]+[(4+k,4+(k+1)%4) for k in range(4)]+[(4,6)]+[(k,4+(k+1)%4) for k in range(4)]+[(4+k,12) for k in range(4)]+[(k,12) for k in range(4)]
        L=Lat(C+Bt+A+[[0,0,0.]],bars,range(8),.125,.05); EA=np.full(L.m,2.); EA[:4]=1.; g=np.tile([1,.7,.3],8)/8
    e0=1e-3; rest=np.arange(4,L.m); t=np.zeros(L.m); t[:4]=e0; d=np.zeros(L.m); d[:4]=.75*e0*np.array([1,-1,1,-1])
    for q in(t,d): q[rest]=np.linalg.lstsq(L.A[:,rest],-L.A@q,rcond=None)[0]
    th=np.r_[EA,(EA+t)/L.l0]; w=np.sqrt(np.linalg.eigvalsh(L.Kt(np.zeros(L.n),th)/L.M[0])); assert np.isfinite(w).all()
    Da=np.hstack([np.zeros((L.m,1)),np.diag(EA)]); Db=np.hstack([(d/L.l0)[:,None],np.diag(EA/L.l0)]); dt=.5/w[-1]; N=min(int(40/dt),40000)//4*4
    P=multisine(np.linspace(.5,2.5,12),np.arange(12)**2*1.,dt,N); Y,D,pk=L.sim(th,Da,Db,5e-3*P,g,dt,4,[0,1,2]); D=D.reshape(-1,1+L.m); y=np.linalg.norm(Y)
    pr=D[:,0]-D[:,1:]@np.linalg.lstsq(D[:,1:],D[:,0],rcond=1e-9)[0]; f0=L.G(np.zeros(L.n))@th
    Y2=L.sim(np.r_[EA,(EA+t+d)/L.l0],Da[:,:1],Db[:,:1],5e-3*P,g,dt,4,[0,1,2],f0=f0)[0]
    rows.append((s,L.K.shape[1],abs(L.A@d).max(),pk,np.linalg.norm(Y2-Y)/y,np.linalg.norm(D[:,0])/y,np.linalg.norm(pr)/y,N*dt)); print(*['%.3g'%x for x in rows[-1]])
csv.writer(open('results/offset.csv','w')).writerows([('s','dimK','equilibrium residual','peak u','rel change nonlinear, 75% pattern','rel sensitivity x 75%','after EA freedom','duration'),*rows])
