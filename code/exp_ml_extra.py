"""Additional machine-learning studies, outside the fixed protocol (25 December 2026).
usage: exp_ml_extra.py PINN seed | AMO seed
PINN: guyed pole N3, data of job EST (same random stream). Physics-informed network, weight 1, first starting point,
      without and with three force gauges (guys 1, 2, 5; 1 % of the reference prestress), with the training history.
      Shooting with equilibrium and the same gauges for comparison.
AMO : guyed node N1, data of job AMO (same random stream). Amortised network without and with two gauge inputs."""
import numpy as np, sys, json, time
from ident import *
job,seed=sys.argv[1],int(sys.argv[2]); rng=np.random.default_rng(7000+seed); rg=np.random.default_rng(9000+seed); out={}
def pinn_g(M,E,y,sig,z0,wt,seed,gauges=None,track=None,nh=130,nc=700,iters=120):
    """baselines.pinn with optional gauge residuals (appended last) and a history of the accepted iterates"""
    L=M.L; n=L.n; rng=np.random.default_rng(seed); T=E.ts[-1]; tc=np.linspace(0,T,nc); Pc=np.interp(tc,np.arange(2*E.N+1)*E.dt/2,E.P); w=rng.uniform(.1,4.6,nh); ph=rng.uniform(0,6.28,nh); us=np.abs(E.P).max(); W=np.zeros((n,nh)); s=sig.mean(); q=np.r_[W.ravel(),w,ph,z0]; m=L.m
    B=np.zeros((m,L.d,n))
    for e in range(m):
        for nd,sg in((L.FI[L.I[e]],1),(L.FI[L.J[e]],-1)):
            if nd>=0: B[e,:,nd*L.d:nd*L.d+L.d]=sg*np.eye(L.d)
    D0=L.X[L.I]-L.X[L.J]; TT=M.D[m:]*L.l0[:,None]-M.D[:m]
    def fun(q):
        W=us*q[:n*nh].reshape(n,nh); w=q[n*nh:n*nh+nh]; ph=q[n*nh+nh:n*nh+2*nh]; z=q[n*nh+2*nh:]; th=M.th(z); c=L.c*(1+z[-1])
        if (th<=0).any(): return np.array([np.inf]),None
        def basis(t): a=np.outer(t,w)+ph; S,C=np.sin(a),np.cos(a); return S,C,t[:,None]
        S,C,t=basis(tc); u=S@W.T; v=(C*w)@W.T; ac=-(S*w*w)@W.T
        D=D0+np.einsum('eki,ti->tek',B,u); l=np.sqrt((D**2).sum(2)); N=D/l[:,:,None]; a_,b_=th[:m],th[m:]; k1=b_-a_/l; F=np.einsum('eki,te,tek->ti',B,k1,D)
        r=(L.M*(ac+c*v)+F-M.f0-Pc[:,None]*E.g); BN=np.einsum('eki,tek->tei',B,N); BB=np.einsum('eki,ekj->eij',B,B); KT=np.einsum('te,eij->tij',k1,BB)+np.einsum('te,tei,tej->tij',a_/l,BN,BN)
        sc=np.sqrt(wt)*np.sqrt(len(E.ts)*3/(nc*n))/s; Q=np.zeros((nc,n,len(q)))
        for j in range(n):
            col=slice(j*nh,(j+1)*nh); Q[:,:,col]+=us*KT[:,:,j][:,:,None]*S[:,None,:]; Q[:,j,col]+=us*L.M[j]*(-(S*w*w)+c*C*w)
        for off,(du,dv,da) in((n*nh,(C*t,C-S*w*t,-(2*w*S+w*w*C*t))),(n*nh+nh,(C,-S*w,-(w*w*C)))):
            for k in range(nh): Uk=np.outer(du[:,k],W[:,k]); Q[:,:,off+k]=np.einsum('tij,tj->ti',KT,Uk)+L.M*(np.outer(da[:,k]+c*dv[:,k],W[:,k]))
        o=n*nh+2*nh; Q[:,:,o:o+M.p]=np.einsum('eki,tek,teq->tiq',B,D,M.D[m:][None]-M.D[:m][None]/l[:,:,None]); Q[:,:,-1]+=L.M*L.c*v
        S,C,t=basis(E.ts); Y=-(S*w*w)@W.T; Jd=np.zeros((len(E.ts),len(E.H),len(q)))
        for h,j in enumerate(E.H): Jd[:,h,j*nh:(j+1)*nh]=-us*S*w*w; Jd[:,h,n*nh:n*nh+nh]=-(2*w*S+w*w*C*t)*W[j]; Jd[:,h,n*nh+nh:n*nh+2*nh]=-(w*w*C)*W[j]
        S0,C0,_=basis(np.zeros(1)); ic=np.r_[(S0@W.T)[0],((C0*w)@W.T)[0]]/s; Ji=np.zeros((2*n,len(q)))
        for j in range(n): Ji[j,j*nh:(j+1)*nh]=us*S0[0]; Ji[n+j,j*nh:(j+1)*nh]=us*C0[0]*w; Ji[j,n*nh+nh:n*nh+2*nh]=C0[0]*W[j]; Ji[n+j,n*nh:n*nh+nh]=C0[0]*W[j]; Ji[n+j,n*nh+nh:n*nh+2*nh]=-S0[0]*w*W[j]
        R=[((Y[:,E.H]-y)/sig).ravel(),(r*sc).ravel(),ic]; JJ=[(Jd/sig[None,:,None]).reshape(-1,len(q)),(Q*sc).reshape(-1,len(q)),Ji/s]
        if gauges is not None:
            gs,ty,ts=gauges; tn=th[m:]*L.l0-th[:m]; R.append((tn[gs]-ty)/ts); Jg=np.zeros((len(gs),len(q))); Jg[:,o:o+M.p]=TT[gs]/ts; JJ.append(Jg)
        return np.concatenate(R),np.vstack(JJ)
    lam=1e-2; r,J=fun(q); C=r@r; ne=1; nd=y.size; t0=time.time(); hist=[]
    if track: hist.append([0,(r[:nd]@r[:nd])/nd,*track(M.th(q[-M.p:]))])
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
        if track: hist.append([it+1,(r[:nd]@r[:nd])/nd,*track(M.th(q[-M.p:]))])
        if dC<1e-6*C or time.time()-t0>240: break
    return M.th(q[-M.p:]),(r[:nd]@r[:nd])/nd,ne,hist
if job=='PINN':
    L=N3(); e0=2e-3; th,t=N3_state(L,rng,e0); f0=L.G(np.zeros(6))@th; c=.05*(1+.1*rng.uniform(-1,1)); EA0=np.r_[5,5,np.ones(8)]; g=np.array([1,.5,.2,-.7,1,.1]); EA=th[:10]
    E=Exp(L,np.linspace(.4,4.,16),rng.uniform(0,6.28,16),1.5e-4,g,60,.025,6,[3,4,5]); y,sig,U=E.data(th,c,.01,rng); tg=lambda h:h[10:]*L.l0-h[:10]
    KT=L.Kt(np.zeros(6),th); Pk=np.linalg.qr(L.K*L.l0[:,None])[0]
    def errs(h): d=tg(h)-t; return [np.linalg.norm(d-Pk@(Pk.T@d))/e0,np.linalg.norm(Pk.T@d)/e0,np.linalg.norm(L.Kt(np.zeros(6),h)-KT)/np.linalg.norm(KT)]
    gs=[2,3,6]; ga=(gs,t[gs]+.01*e0*rg.normal(size=3),.01*e0); q=np.random.default_rng(100*seed); M=Model(L,EA0,e0,f0); z0=np.r_[.1*q.uniform(-1,1,10),.5*q.uniform(-1,1,4),0.]
    for nm,G in(('none',None),('gauges',ga)):
        t1=time.time(); h,C,ne,hist=pinn_g(M,E,y,sig,z0,1.,seed,G,errs); out['network, '+nm]=dict(cost=C,evals=ne,time=time.time()-t1,err=errs(h),hist=hist)
        t1=time.time(); z,r,J,C2,ne=fit(M,E,y,sig,z0.copy(),G); h=M.th(z); out['shooting, '+nm]=dict(cost=(r[:y.size]@r[:y.size])/y.size,evals=ne,time=time.time()-t1,err=errs(h))
    out['start']=errs(M.th(z0))
if job=='AMO':
    L=N1g(); e0=2e-3; EA0=np.array([1,1,1,1,5.]); M=Model(L,EA0,e0,np.zeros(3)); E=Exp(L,np.linspace(.4,3.,12),np.arange(12)**2.,3e-3,[1,.8,.5],60,.05,6,[0,1,2]); n=3600
    pat=L.S; Z=np.zeros((n,M.p)); Z[:,:5]=.1*rng.uniform(-1,1,(n,5)); Z[:,5:7]=rng.uniform(-1,1,(n,2)); Y=[]; TG=[]
    for z in Z: Y.append(M.pred(E,z)[0].ravel()); h=M.th(z); TG.append((h[5:]*L.l0-h[:5])[[0,1]])
    Y=np.array(Y); s=np.sqrt((Y**2).mean()); Y=Y+.01*s*rng.normal(size=Y.shape); tr=slice(0,3000); te=slice(3000,None); mu=Y[tr].mean(0); V=np.linalg.svd(Y[tr]-mu,full_matrices=False)[2][:20]; F=(Y-mu)@V.T; F/=F[tr].std(0)+1e-12
    T=np.hstack([Z[:,:5]/.0577,Z[:,5:7]/.577]); TG=np.array(TG)+.01*e0*rg.normal(size=(n,2)); FG=np.hstack([F,(TG-TG[tr].mean(0))/TG[tr].std(0)])
    def fw(x,W): a=np.tanh(x@W[0]+W[1]); b=np.tanh(a@W[2]+W[3]); return a,b,b@W[4]+W[5]
    def train(F,r):
        ni=F.shape[1]; W=[r.normal(size=(ni,64))/np.sqrt(ni),np.zeros(64),r.normal(size=(64,64))/8,np.zeros(64),np.zeros((64,7)),np.zeros(7)]; m=[0*w for w in W]; v=[0*w for w in W]
        for it in range(6000):
            i=r.integers(0,3000,128); x,tt=F[i],T[i]; a,b,o=fw(x,W); d=2*(o-tt)/128; gb=d@W[4].T*(1-b*b); ga=gb@W[2].T*(1-a*a); G=[x.T@ga,ga.sum(0),a.T@gb,gb.sum(0),b.T@d,d.sum(0)]; lr=2e-3*.5*(1+np.cos(np.pi*it/6000))
            for k in range(6): m[k]=.9*m[k]+.1*G[k]; v[k]=.999*v[k]+.001*G[k]**2; W[k]=W[k]-lr*m[k]/(1-.9**(it+1))/(np.sqrt(v[k]/(1-.999**(it+1)))+1e-8)
        o=fw(F[te],W)[2]; return o,1-((o-T[te])**2).mean(0)/T[te].var(0)
    o1,R1=train(F,rng); o2,R2=train(FG,rg); out=dict(R2_none=list(R1),R2_gauges=list(R2),dimK=L.K.shape[1])
    if seed==1: out.update(true=T[te].tolist(),pred_none=o1.tolist(),pred_gauges=o2.tolist())
json.dump(out,open(f'results/raw_ml/{job}_{seed}.json','w'),default=float)
print(job,seed,{k:(v if not isinstance(v,dict) else {a:b for a,b in v.items() if a!='hist'}) for k,v in out.items() if k not in('true','pred_none','pred_gauges')})
