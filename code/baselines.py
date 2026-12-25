import numpy as np
from ident import *
def free_nls(L,E,y,sig,M,z0,f0):
    """unknown a,b of every bar and damping; equilibrium not imposed, dead load known"""
    m=L.m; h0=M.th(z0); S=h0.copy(); Da=np.hstack([np.diag(S[:m]),np.zeros((m,m+1))]); Db=np.hstack([np.zeros((m,m)),np.diag(S[m:]),np.zeros((m,1))])
    # the core sensitivity holds the preload fixed, so the unbalanced force at x0 enters through its own columns
    def fun(z):
        h=S*(1+z[:-1])
        if (h<=0).any(): return np.array([np.inf]),None
        Y,J,_=L.sim(h,Da,Db,E.P,E.g,E.dt,E.skip,E.H,c=L.c*(1+z[-1]),f0=f0,cp=2*m); J[:,:,-1]*=L.c; return ((Y-y)/sig).ravel(),(J/sig[None,:,None]).reshape(-1,2*m+1)
    z,r,J,C,ne=lm(fun,np.zeros(2*m+1)); return S*(1+z[:-1]),C/r.size,ne
def linear_fit(M,E,y,sig,z0):
    """same unknowns, response of the linearised structure (tangent stiffness at x0)"""
    L=M.L; n=L.n; dK=np.array([L.Kt(np.zeros(n),M.D[:,q]) for q in range(M.p-1)])
    def fun(z):
        K=L.Kt(np.zeros(n),M.th(z)); c=L.c*(1+z[-1]); w2,Q=np.linalg.eigh(K/L.M[0])
        if w2[0]<=0: return np.array([np.inf]),None
        u=np.zeros((n,M.p+1)); v=u.copy(); P=E.P
        def f(u,v,p): a=-(K@u)/L.M[0]-c*v; a[:,0]+=p*E.g/L.M[0]; a[:,1:-1]-=np.einsum('qij,j->iq',dK,u[:,0])/L.M[0]; a[:,-1]-=L.c*v[:,0]; return a
        out=[]; h=E.dt
        for s in range(E.N+1):
            k1=f(u,v,P[2*s])
            if s%E.skip==0: out.append(k1[E.H])
            if s==E.N: break
            k2=f(u+h/2*v,v+h/2*k1,P[2*s+1]);k3=f(u+h/2*(v+h/2*k1),v+h/2*k2,P[2*s+1]);k4=f(u+h*(v+h/2*k2),v+h*k3,P[2*s+2])
            u=u+h*v+h*h/6*(k1+k2+k3); v=v+h/6*(k1+2*k2+2*k3+k4)
        o=np.array(out); return ((o[:,:,0]-y)/sig).ravel(),(o[:,:,1:]/sig[None,:,None]).reshape(-1,M.p)
    z,r,J,C,ne=lm(fun,z0); return M.th(z),C/r.size,ne
def pinn(M,E,y,sig,z0,wt,seed,nh=130,nc=700,iters=120):
    """soft-penalty network: u_i(t)=sum_k W_ik sin(w_k t+f_k) with trainable W,w,f and theta(z); loss = data misfit/noise^2 + wt * residual^2 (scaled by the same noise) + initial conditions. Levenberg-Marquardt."""
    L=M.L; n=L.n; rng=np.random.default_rng(seed); T=E.ts[-1]; tc=np.linspace(0,T,nc); Pc=np.interp(tc,np.arange(2*E.N+1)*E.dt/2,E.P); w=rng.uniform(.1,4.6,nh); ph=rng.uniform(0,6.28,nh); us=np.abs(E.P).max(); W=np.zeros((n,nh)); s=sig.mean(); q=np.r_[W.ravel(),w,ph,z0]; m=L.m
    B=np.zeros((m,L.d,n))
    for e in range(m):
        for nd,sg in((L.FI[L.I[e]],1),(L.FI[L.J[e]],-1)):
            if nd>=0: B[e,:,nd*L.d:nd*L.d+L.d]=sg*np.eye(L.d)
    D0=L.X[L.I]-L.X[L.J]
    def fun(q):
        W=us*q[:n*nh].reshape(n,nh); w=q[n*nh:n*nh+nh]; ph=q[n*nh+nh:n*nh+2*nh]; z=q[n*nh+2*nh:]; th=M.th(z); c=L.c*(1+z[-1])
        if (th<=0).any(): return np.array([np.inf]),None
        def basis(t): a=np.outer(t,w)+ph; S,C=np.sin(a),np.cos(a); return S,C,t[:,None]
        S,C,t=basis(tc); u=S@W.T; v=(C*w)@W.T; ac=-(S*w*w)@W.T
        D=D0+np.einsum('eki,ti->tek',B,u); l=np.sqrt((D**2).sum(2)); N=D/l[:,:,None]; a_,b_=th[:m],th[m:]; k1=b_-a_/l; F=np.einsum('eki,te,tek->ti',B,k1,D)
        r=(L.M*(ac+c*v)+F-M.f0-Pc[:,None]*E.g); BN=np.einsum('eki,tek->tei',B,N); BB=np.einsum('eki,ekj->eij',B,B); KT=np.einsum('te,eij->tij',k1,BB)+np.einsum('te,tei,tej->tij',a_/l,BN,BN)
        sc=np.sqrt(wt)*np.sqrt(len(E.ts)*3/(nc*n))/s; Q=np.zeros((nc,n,len(q)))
        dB=S; Lin=lambda du,dv,da,j: L.M[j]*(da+c*dv)
        for j in range(n):
            col=slice(j*nh,(j+1)*nh); Q[:,:,col]+=us*KT[:,:,j][:,:,None]*S[:,None,:]; Q[:,j,col]+=us*L.M[j]*(-(S*w*w)+c*C*w)
        # frequencies and phases
        for off,(du,dv,da) in((n*nh,(C*t,C-S*w*t,-(2*w*S+w*w*C*t))),(n*nh+nh,(C,-S*w,-(w*w*C)))):
            for k in range(nh): Uk=np.outer(du[:,k],W[:,k]); Q[:,:,off+k]=np.einsum('tij,tj->ti',KT,Uk)+L.M*(np.outer(da[:,k]+c*dv[:,k],W[:,k]))
        o=n*nh+2*nh; Q[:,:,o:o+M.p]=np.einsum('eki,tek,teq->tiq',B,D,M.D[m:][None]-M.D[:m][None]/l[:,:,None]); Q[:,:,-1]+=L.M*L.c*v
        S,C,t=basis(E.ts); Y=-(S*w*w)@W.T; Jd=np.zeros((len(E.ts),len(E.H),len(q)))
        for h,j in enumerate(E.H): Jd[:,h,j*nh:(j+1)*nh]=-us*S*w*w; Jd[:,h,n*nh:n*nh+nh]=-(2*w*S+w*w*C*t)*W[j]; Jd[:,h,n*nh+nh:n*nh+2*nh]=-(w*w*C)*W[j]
        S0,C0,_=basis(np.zeros(1)); ic=np.r_[(S0@W.T)[0],((C0*w)@W.T)[0]]/s; Ji=np.zeros((2*n,len(q)))
        for j in range(n): Ji[j,j*nh:(j+1)*nh]=us*S0[0]; Ji[n+j,j*nh:(j+1)*nh]=us*C0[0]*w; Ji[j,n*nh+nh:n*nh+2*nh]=C0[0]*W[j]; Ji[n+j,n*nh:n*nh+nh]=C0[0]*W[j]; Ji[n+j,n*nh+nh:n*nh+2*nh]=-S0[0]*w*W[j]
        return np.r_[((Y[:,E.H]-y)/sig).ravel(),(r*sc).ravel(),ic],np.vstack([(Jd/sig[None,:,None]).reshape(-1,len(q)),(Q*sc).reshape(-1,len(q)),Ji/s])
    import time as _t
    # normal-equation LM (many columns)
    lam=1e-2; r,J=fun(q); C=r@r; ne=1; nd=y.size; t0=_t.time()
    for it in range(iters):
        A=J.T@J; g=J.T@r; d=np.diag(A).copy()+1e-12*np.diag(A).max(); ok=False
        for _ in range(8):
            try: st=-np.linalg.solve(A+np.diag(lam*d),g)
            except np.linalg.LinAlgError: lam*=8;continue
            r2,J2=fun(q+st); ne+=1; C2=r2@r2
            if np.isfinite(C2) and C2<C: ok=True;break
            lam*=6
        if not ok: break
        dC=C-C2; q,r,J,C=q+st,r2,J2,C2; lam/=5
        if dC<1e-6*C or _t.time()-t0>240: break
    return M.th(q[-M.p:]),(r[:nd]@r[:nd])/nd,ne
