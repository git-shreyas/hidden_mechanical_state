"""Forward model and exact sensitivities for elastic pin-jointed lattices (inversion code).
Bar: V = b l^2/2 - a l, a = EA, b = EA/L. Unknown theta=(a,b); forces are linear in theta.
RK4 in time with the variational equations; output is nodal acceleration."""
import numpy as np, numba as nb
@nb.njit(cache=True,fastmath=False)
def rhs(X,I,J,FI,a,b,DA,DB,u,v,U,W,M,c,cp,f):
    """returns acceleration and its parameter sensitivity; FI[node] = free index or -1. cp = column index of damping (or -1)"""
    d=X.shape[1]; n=u.shape[0]; p=U.shape[1]; m=I.shape[0]
    A=f-c*M*v; S=np.zeros((n,p))
    dl=np.empty(d); du=np.empty((d,p))
    for e in range(m):
        i=FI[I[e]]; j=FI[J[e]]; l2=0.
        for k in range(d):
            x=X[I[e],k]-X[J[e],k]
            if i>=0: x+=u[i*d+k]
            if j>=0: x-=u[j*d+k]
            dl[k]=x; l2+=x*x
        l=np.sqrt(l2)
        for k in range(d):
            F=(b[e]-a[e]/l)*dl[k]
            if i>=0: A[i*d+k]-=F
            if j>=0: A[j*d+k]+=F
        for q in range(p):
            pr=0.
            for k in range(d):
                s=0.
                if i>=0: s+=U[i*d+k,q]
                if j>=0: s-=U[j*d+k,q]
                du[k,q]=s; pr+=s*dl[k]
            g=DB[e,q]-DA[e,q]/l+a[e]*pr/(l2*l)
            for k in range(d):
                F=(b[e]-a[e]/l)*du[k,q]+g*dl[k]
                if i>=0: S[i*d+k,q]-=F
                if j>=0: S[j*d+k,q]+=F
    for r in range(n):
        for q in range(p): S[r,q]=(S[r,q]-c*M[r]*W[r,q])/M[r]
        if cp>=0: S[r,cp]-=v[r]
        A[r]/=M[r]
    return A,S
@nb.njit(cache=True)
def run(X,I,J,FI,a,b,DA,DB,M,c,cp,f0,P,g,dt,skip,H):
    """P[2*step] load at half steps (scalar), g spatial vector. returns y[nt,nH], dy[nt,nH,p], peak u"""
    n=M.shape[0]; p=DA.shape[1]; N=(P.shape[0]-1)//2; nt=N//skip+1
    u=np.zeros(n);v=np.zeros(n);U=np.zeros((n,p));W=np.zeros((n,p)); Y=np.zeros((nt,H.shape[0]));D=np.zeros((nt,H.shape[0],p)); pk=0.
    for s in range(N+1):
        k1,K1=rhs(X,I,J,FI,a,b,DA,DB,u,v,U,W,M,c,cp,f0+P[2*s]*g)
        if s%skip==0:
            for h in range(H.shape[0]):
                Y[s//skip,h]=k1[H[h]]
                for q in range(p): D[s//skip,h,q]=K1[H[h],q]
        if s==N: break
        fm=f0+P[2*s+1]*g; fe=f0+P[2*s+2]*g
        k2,K2=rhs(X,I,J,FI,a,b,DA,DB,u+.5*dt*v,v+.5*dt*k1,U+.5*dt*W,W+.5*dt*K1,M,c,cp,fm)
        k3,K3=rhs(X,I,J,FI,a,b,DA,DB,u+.5*dt*(v+.5*dt*k1),v+.5*dt*k2,U+.5*dt*(W+.5*dt*K1),W+.5*dt*K2,M,c,cp,fm)
        k4,K4=rhs(X,I,J,FI,a,b,DA,DB,u+dt*(v+.5*dt*k2),v+dt*k3,U+dt*(W+.5*dt*K2),W+dt*K3,M,c,cp,fe)
        u=u+dt*v+dt*dt/6*(k1+k2+k3); U=U+dt*W+dt*dt/6*(K1+K2+K3)
        v=v+dt/6*(k1+2*k2+2*k3+k4); W=W+dt/6*(K1+2*K2+2*K3+K4)
        pk=max(pk,np.abs(u).max())
    return Y,D,pk
class Lat:
    def __init__(s,X,bars,free,M,c):
        s.X=np.array(X,float); s.d=s.X.shape[1]; s.bars=[tuple(b) for b in bars]; s.m=len(bars); s.I=np.array([b[0] for b in bars]); s.J=np.array([b[1] for b in bars])
        s.free=list(free); s.FI=np.full(len(s.X),-1); s.FI[s.free]=np.arange(len(s.free)); s.n=len(s.free)*s.d
        s.M=np.repeat(np.broadcast_to(np.asarray(M,float),(len(s.free),)),s.d).copy(); s.c=float(c)
        s.l0=s.geo(np.zeros(s.n))[1]
        A=s.G(np.zeros(s.n))[:,s.m:]/s.l0; s.A=A                      # internal nodal force per unit tension
        sv=np.linalg.svd(A); r=int((sv[1]>1e-10*sv[1][0]).sum()); s.S=sv[2][r:].T; s.K=s.kernel()
    def conf(s,u): X=s.X.copy(); X[s.free]+=np.asarray(u).reshape(-1,s.d); return X
    def geo(s,u): X=s.conf(u); D=X[s.I]-X[s.J]; l=np.linalg.norm(D,axis=1); return D/l[:,None],l
    def G(s,u):
        n,l=s.geo(u); G=np.zeros((s.n,2*s.m)); d=s.d
        for e in range(s.m):
            for nd,sg in((s.FI[s.I[e]],1),(s.FI[s.J[e]],-1)):
                if nd>=0: G[nd*d:nd*d+d,e]=-sg*n[e]; G[nd*d:nd*d+d,s.m+e]=sg*l[e]*n[e]
        return G
    def Kt(s,u,th):
        n,l=s.geo(u); d=s.d; K=np.zeros((s.n,s.n)); a,b=th[:s.m],th[s.m:]
        for e in range(s.m):
            B=b[e]*np.eye(d)-a[e]/l[e]*(np.eye(d)-np.outer(n[e],n[e])); i,j=s.FI[s.I[e]],s.FI[s.J[e]]
            for p,sp in((i,1),(j,-1)):
                for q,sq in((i,1),(j,-1)):
                    if p>=0 and q>=0: K[p*d:p*d+d,q*d:q*d+d]+=sp*sq*B
        return K
    def anch(s,f):
        node=s.free[f]; return [(e,s.J[e] if s.I[e]==node else s.I[e]) for e in range(s.m) if (s.I[e]==node and s.FI[s.J[e]]<0) or (s.J[e]==node and s.FI[s.I[e]]<0)]
    def kernel(s):
        """columns: change of b along K (Theorem 1)"""
        out=[]
        for f in range(len(s.free)):
            es=s.anch(f)
            if not es: continue
            C=np.array([[1,*s.X[a]] for _,a in es]).T; sv=np.linalg.svd(C); r=int((sv[1]>1e-10*sv[1][0]).sum())
            for w in sv[2][r:]: z=np.zeros(s.m); z[[e for e,_ in es]]=w; out.append(z)
        return np.array(out).T if out else np.zeros((s.m,0))
    def params(s,EA,e0,damp=True):
        """columns: relative EA (rest strain fixed tension), self-stress coordinates in units e0*mean EA, relative damping"""
        k=s.S.shape[1]; Da=np.hstack([np.diag(EA),np.zeros((s.m,k+damp))]); Db=np.hstack([np.diag(EA/s.l0),s.S/s.l0[:,None]*e0*np.mean(EA),np.zeros((s.m,int(damp)))])
        return Da,Db
    def sim(s,th,Da,Db,P,g,dt,skip,H,c=None,f0=None,cp=-1):
        f0=s.G(np.zeros(s.n))@th if f0 is None else f0; c=s.c if c is None else c
        return run(s.X,s.I,s.J,s.FI,th[:s.m],th[s.m:],Da,Db,s.M,c,cp,f0,P,g,dt,skip,np.array(H))
def multisine(freqs,ph,dt,N,ramp=.05):
    t=np.arange(2*N+1)*dt/2; r=np.clip(t/(ramp*t[-1]),0,1); return (r**3*(10-15*r+6*r*r))*np.sin(np.outer(t,freqs)+ph).sum(1)/np.sqrt(len(freqs)/2)
