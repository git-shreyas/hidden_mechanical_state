"""Independent reference solver, no code shared with hms_core: bars given by (EA, rest length) and any strain law,
corotational truss force, average-acceleration Newmark with Newton iteration, sparse-free dense algebra."""
import numpy as np
def bar(law,EA,L,l):
    r=l/L
    if law=='engineering': return EA*(r-1),EA/L
    if law=='green': return EA*r*(r*r-1)/2,EA*(3*r*r-1)/2/L
    if law=='hencky': return EA*np.log(r)/r,EA*(1-np.log(r))/r**2/L
class Ref:
    def __init__(s,X,bars,free,mass,c,EA,L,law='engineering'):
        s.X=np.array(X,float);s.bars=bars;s.free=list(free);s.d=s.X.shape[1];s.dof={n:[k*s.d+q for q in range(s.d)] for k,n in enumerate(free)}
        s.n=len(free)*s.d;s.mass=np.repeat(mass*np.ones(len(free)),s.d);s.c=c;s.EA=np.array(EA,float);s.L=np.array(L,float);s.law=law
        T=[];
        for i,j in bars:
            B=np.zeros((s.d,s.n))
            if i in s.dof: B[range(s.d),s.dof[i]]=1
            if j in s.dof: B[range(s.d),s.dof[j]]-=1
            T.append(B)
        s.B=np.array(T); s.D0=np.array([s.X[i]-s.X[j] for i,j in bars])
    def fk(s,u,tang=True):
        D=s.D0+s.B@u; l=np.sqrt((D*D).sum(1)); N,k=bar(s.law,s.EA,s.L,l); n=D/l[:,None]
        f=np.einsum('ekn,ek->n',s.B,N[:,None]*n)
        if not tang: return f,N
        nn=np.einsum('ei,ej->eij',n,n); H=(k[:,None,None]*nn+(N/l)[:,None,None]*(np.eye(s.d)-nn)); return f,np.einsum('eia,eij,ejb->ab',s.B,H,s.B,optimize=True)
    def newmark(s,load,T,dt,every=1):
        """load(t)->vector added to the static preload. returns t,u,acc,N"""
        u=np.zeros(s.n);v=u.copy();f0,_=s.fk(u);a=(load(0.)+f0-f0)/s.mass;Us=[u.copy()];As=[a.copy()];Ns=[s.fk(u,False)[1]]
        for k in range(1,int(round(T/dt))+1):
            p=load(k*dt)+f0; un=u+dt*v+dt*dt/2*a
            for it in range(25):
                an=4/dt**2*(un-u-dt*v)-a; vn=v+dt/2*(a+an); f,K=s.fk(un); r=p-f-s.c*s.mass*vn-s.mass*an
                if np.abs(r).max()<1e-13*(1+np.abs(p).max()): break
                un=un+np.linalg.solve(K+np.diag(s.mass*(4/dt**2+2*s.c/dt)),r)
            u,v,a=un,vn,an
            if k%every==0: Us.append(u.copy());As.append(a.copy());Ns.append(s.fk(u,False)[1])
        return np.array(Us),np.array(As),np.array(Ns)
    def path(s,p,dl,lmax,stop='stab',nb=None,cap=None,jump=None):
        """arc-length free static path by load steps with bisection: load at first loss of positive definiteness, or first slack / member overload if stop='range'"""
        jump=.02*s.L.min() if jump is None else jump   # largest accepted step: rejects snapping to a remote branch
        f0,_=s.fk(np.zeros(s.n));u=np.zeros(s.n);lam=0.;h=dl
        while lam<lmax and h>dl*1e-7:
            w=u.copy();ok=False
            for it in range(40):
                f,K=s.fk(w);r=f0+(lam+h)*p-f
                if np.abs(r).max()<1e-13: ok=True;break
                try: w=w+np.linalg.solve(K,r)
                except np.linalg.LinAlgError: break
                if not np.isfinite(w).all() or np.abs(w-u).max()>4*jump: break
            if ok: ok=np.abs(w-u).max()<jump and np.linalg.eigvalsh(s.fk(w)[1])[0]>0
            if ok and stop=='range':
                N=s.fk(w,False)[1]; ok=(N[nb]>0).all() and (N>-cap).all()
            if ok: u=w;lam+=h
            else: h/=2
        return lam,u

def record(R,load,ts,rtol=1e-10,atol=1e-13):
    """accelerations at ts from an adaptive 8th-order integrator with the reference force routine"""
    from scipy.integrate import solve_ivp
    f0,_=R.fk(np.zeros(R.n)); acc=lambda t,y:(load(t)+f0-R.fk(y[:R.n],False)[0])/R.mass-R.c*y[R.n:]
    S=solve_ivp(lambda t,y:np.r_[y[R.n:],acc(t,y)],(0,ts[-1]),np.zeros(2*R.n),method='DOP853',rtol=rtol,atol=atol,t_eval=ts,max_step=1.5)
    return np.array([acc(t,S.y[:,k]) for k,t in enumerate(ts)]),S.y[:R.n].T
