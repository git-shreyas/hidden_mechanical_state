"""Certificate (Theorem 6) in the metric of the nominal tangent stiffness. Set {th+Bz+K-directions, |z|<=1}.
guys: indices that must stay taut -> also bounds their tension over the tube and the set (then K must be inside B)."""
import numpy as np
C3=2/np.sqrt(3)
def certify(L,th,B,p,ds,guys=None,nmax=3000,lmax=np.inf):
    n,d,m=L.n,L.d,L.m; G0=L.G(np.zeros(n)); f0=G0@th; assert np.abs(G0@B).max()<1e-9*np.abs(th).max()
    amax=th[:m]+np.linalg.norm(B[:m],axis=1); Bm=[]
    for e in range(m):
        M=np.zeros((d,n))
        for nd,s in((L.FI[L.I[e]],1),(L.FI[L.J[e]],-1)):
            if nd>=0: M[:,nd*d:nd*d+d]=s*np.eye(d)
        Bm.append(M)
    z=np.zeros(n+1); dr=np.r_[np.linalg.solve(L.Kt(np.zeros(n),th),p),1.]; lam=np.nan; prev=None; hist=None; shrink=0; msg='steps'; h0=ds
    for it in range(nmax):
        x=z[:n]; K=L.Kt(x,th); w,Q=np.linalg.eigh(K)
        if w[0]<=0: msg='nominal limit';break
        R=Q/np.sqrt(w)@Q.T; dK=np.array([R@L.Kt(x,B[:,k])@R for k in range(B.shape[1])]); eta=np.sqrt(np.linalg.norm(np.einsum('kab,kbc->ac',dK,dK),2)); res=np.linalg.norm(R@(L.G(x)-G0)@B,2)+np.linalg.norm(R@(L.G(x)@th-f0-z[n]*p))
        if eta>=1: msg='set too large';break
        nv,l=L.geo(x); BR=[b@R for b in Bm]; g=np.array([np.linalg.norm(b,2) for b in BR]); GG=np.array([b.T@b for b in BR]); best=None
        tn=th[m:]*l-th[:m]; tB=np.linalg.norm(B[m:]*l[:,None]-B[:m],axis=1); bmax=th[m:]+np.linalg.norm(B[m:],axis=1)
        for r in np.geomspace(1e-4,.5,50)*(l/g).min():
            if guys is not None and (tn-tB-bmax*g*r)[guys].min()<=0: break
            c=amax*C3*g*r/(l-g*r)**2; mu=1-eta-np.linalg.norm(np.tensordot(c,GG,1),2)
            if mu>0 and (best is None or mu*r-res>best[0]): best=(mu*r-res,r,mu)
        if best is None or best[0]<=0: msg='no room';break
        room,r,mu=best; K12=Q*np.sqrt(w)@Q.T
        if prev is not None and np.linalg.norm(K12@prev[1],2)*prev[2]+np.linalg.norm(K12@(x-prev[0]))>r:
            if hist is not None and shrink<8: z,dr,prev,lam,h0=hist; h0/=2; shrink+=1; hist=(z,dr,prev,lam,h0); z,dr,prev,lam,msg2=step(L,th,p,f0,z,dr,prev,lam,h0,hroom); 
            else: msg='link';break
            if msg2!='ok': msg=msg2;break
            continue
        hist=(z.copy(),dr.copy(),prev,lam,h0); hroom=(room,mu,res,R,x.copy())
        z,dr,prev,lam,m2=step(L,th,p,f0,z,dr,prev,lam,h0,hroom)
        if m2!='ok': msg=m2;break
        h0=min(ds,2*h0)
        if lam>=lmax: msg='target reached';break
    return lam,it,msg
def step(L,th,p,f0,z,dr,prev,lam,h,hr):
    room,mu,res,R,x=hr; n=L.n; K=L.Kt(x,th); tv=np.linalg.svd(np.c_[K,-p])[2][-1]; tv=tv*(np.sign(tv@dr) or 1); pn=np.linalg.norm(R@p)
    for _ in range(30):
        z1=z+h*tv
        for _ in range(25):
            F=np.r_[L.G(z1[:n])@th-f0-z1[n]*p,(z1-z-h*tv)@tv]
            if np.abs(F).max()<1e-13*np.abs(th).max(): break
            z1=z1-np.linalg.solve(np.vstack([np.c_[L.Kt(z1[:n],th),-p],tv]),F)
        dl=z1[n]-z[n]
        if 0<dl and dl*pn<=.3*room and np.abs(F).max()<1e-12*np.abs(th).max(): return z1,tv,(x,R,(res+dl*pn)/mu),z1[n],'ok'
        h/=2
    return z,dr,prev,lam,'limit reached'
