"""Identification experiments. usage: exp_id.py job seed"""
import numpy as np, sys, json, time
from ident import *; from certify_strict import certify
job,seed=sys.argv[1],int(sys.argv[2]); rng=np.random.default_rng(7000+seed); res=[]
def save(): json.dump(res,open(f'results/raw/AM{job}_{seed}.json','w'),indent=0,default=float)
if job=='N4':
    L=N4(); H=H4; t=H*H*(rng.uniform(-.1,.1)*np.ones(4)+rng.uniform(-.05,.05)*np.array([1,-1,-1,1])); t=L.S@(L.S.T@t); EA=np.array([1,1,R4,R4])*(1+.05*rng.uniform(-1,1,4)); th=np.r_[EA,(EA+t)/L.l0]; f0=L.G(np.zeros(2))@th; c=.02*(1+.1*rng.uniform(-1,1))
    R=Ref(L.X,L.bars,[0],1.,c,EA,EA/th[4:]); p=np.array([0,-1.]); lc=R.path(p,1e-7,1e-4,jump=.002)[0]; wx,wy=1.45,.029
    XY=('xy',[1,2e-3],[0,1],[.6*wy,.9*wy,1.1*wy,1.6*wy,.8*wx,.97*wx,1.1*wx]); XO=('x only',[1,0],[0],[.8*wx,.8*wx+wy*.95,.97*wx,1.1*wx])
    for lay,g,Hs,fr in (XY,XO,('xy, mass +1 %',)+XY[1:],('xy, mass -1 %',)+XY[1:]):
        E=Exp(L,fr,rng.uniform(0,6.28,len(fr)),6e-4,g,1500,.05,12,Hs)
        clean,_,U=E.data(th,c,0,rng); s0=np.sqrt((clean**2).mean(0))
        Li=N4(); Li.M=L.M*(1+.01*(('+1' in lay)-('-1' in lay)))
        for nz in((.003,.01,.03) if 'mass' not in lay else (.01,)):
            y=clean+nz*s0*rng.normal(size=clean.shape); M=Model(Li,np.array([1,1,R4,R4]),.1*H*H,f0); t1=time.time(); z,r,J,C,ne=fit(M,E,y,nz*s0,np.zeros(M.p)); B,Bz,k=conf(M,J); h=M.th(z)
            ztrue=np.linalg.lstsq(M.D,np.r_[EA,th[4:]]-M.th0,rcond=None)[0]; ztrue[-1]=c/.02-1; Up=np.linalg.svd(J,full_matrices=False); q=((Up[1][:k]*(Up[2][:k]@(z-ztrue)))**2).sum()
            Eh=h[:4]; lh=np.nan
            try: lh=Ref(L.X,L.bars,[0],1.,c,Eh,Eh/h[4:]).path(p,1e-7,1e-4,jump=.002)[0]
            except Exception: pass
            cer,it,msg=certify(L,h,B,p,H*5e-3,nmax=8000); K=lambda q_:L.Kt(np.zeros(2),q_)
            res.append(dict(seed=seed,layout=lay,noise=nz,peak_x=abs(U[:,0]).max(),peak_y=abs(U[:,1]).max(),cost=C/r.size,evals=ne,rank=k,p=M.p,inside=bool(q<=chi2.ppf(.95,k)),lc=lc,lc_hat=lh,cert=cer,msg=msg,steps=it,err_EA=np.abs(h[:4]/EA-1).max(),err_Kyy=K(h)[1,1]/K(th)[1,1]-1,err_t_K=((h[4:]*L.l0-h[:4])-t)@np.array([.5,-.5,-.5,.5])/H/H,time=time.time()-t1)); save()
if job in('N3','EST'):
    L=N3(); e0=2e-3; th,t=N3_state(L,rng,e0); f0=L.G(np.zeros(6))@th; c=.05*(1+.1*rng.uniform(-1,1)); EA0=np.r_[5,5,np.ones(8)]; g=np.array([1,.5,.2,-.7,1,.1]); EA=th[:10]
    E=Exp(L,np.linspace(.4,4.,16),rng.uniform(0,6.28,16),1.5e-4,g,200 if job=='N3' else 60,.025,6,[3,4,5]); y,sig,U=E.data(th,c,.01,rng); R=Ref(L.X,L.bars,[0,1],1.,c,EA,EA/th[10:]); Nmin=min(R.fk(u,False)[1][2:].min() for u in U[::5]); tg=lambda h:h[10:]*L.l0-h[:10]
    if job=='N3':
        p=np.array([0,0,0,1.,0,0]); ev,_=R.path(p,1e-4,1.,stop='range',nb=list(range(2,10)),cap=np.inf,jump=.05); lst,_=R.path(p,1e-3,1.,jump=.05)
        gs=[2,3,6]; ty=t[gs]+.01*e0*rng.normal(size=3)
        for nm,ga in(('gauges',(gs,ty,.01*e0)),('no gauges',None)):
            M=Model(L,EA0,e0,f0); t1=time.time(); q=np.random.default_rng(9000+seed); best=None
            for st in range(12):
                z0=np.zeros(M.p) if st==0 else np.r_[.1*q.uniform(-1,1,10),.5*q.uniform(-1,1,4),0.]
                f=fit(M,E,y,sig,z0,ga)
                if best is None or f[3]<best[3]: best=f
                if best[3]/best[1].size<=1.1: break
            z,r,J,C,ne=best; B,_,k=conf(M,J); h=M.th(z)
            if ga is None: BB=np.hstack([B,np.vstack([np.zeros((10,3)),L.K])*1e3*e0])     # K unrestricted
            else: BB=B
            cer,it,msg=certify(L,h,BB,p,2e-4,guys=np.arange(2,10)); cb,_,mb=certify(L,h,B,p,5e-3,nmax=150)
            res.append(dict(seed=seed,case=nm,starts=st+1,cost=C/r.size,rank=k,p=M.p,event=ev,stab=lst,cert=cer,msg=msg,cert_bilateral=cb,msg_b=mb,min_guy=Nmin/e0,err_EA=np.abs(h[:10]/EA-1).max(),err_t=np.abs(tg(h)-t)[2:].max()/e0,time=time.time()-t1)); save()
    else:
        from baselines import free_nls,linear_fit,pinn
        KT=L.Kt(np.zeros(6),th); Pk=L.K*L.l0[:,None]; Pk=np.linalg.qr(Pk)[0]
        def score(nm,h,C,ne,dt,start): dtn=tg(h)-t; res.append(dict(seed=seed,method=nm,start=start,cost=C,evals=ne,time=dt,err_EA=np.abs(h[:10]/EA-1).max(),err_K=np.linalg.norm(L.Kt(np.zeros(6),h)-KT)/np.linalg.norm(KT),err_t_visible=np.linalg.norm(dtn-Pk@(Pk.T@dtn))/e0,err_t_hidden=np.linalg.norm(Pk.T@dtn)/e0,guy1=tg(h)[2]/e0,guy1_true=t[2]/e0)); save()
        for st in range(3):
            q=np.random.default_rng(100*seed+st); M=Model(L,EA0,e0,f0); z0=np.r_[.1*q.uniform(-1,1,10),.5*q.uniform(-1,1,4),0.]
            t1=time.time(); z,r,J,C,ne=fit(M,E,y,sig,z0*np.r_[np.ones(10),np.ones(4),1]); score('projected',M.th(z-np.r_[np.zeros(M.p)]),C/r.size,ne,time.time()-t1,st)
            t1=time.time(); h,C,ne=free_nls(L,E,y,sig,M,z0,f0); score('all bars free',h,C,ne,time.time()-t1,st)
            t1=time.time(); h,C,ne=linear_fit(M,E,y,sig,z0); score('linearised',h,C,ne,time.time()-t1,st)
            if st==0:
                for wt in(.1,1.,10.): t1=time.time(); h,C,ne=pinn(M,E,y,sig,z0,wt,seed); score(f'network, weight {wt:g}',h,C,ne,time.time()-t1,st)
if job=='AMO':
    L=N1g(); e0=2e-3; EA0=np.array([1,1,1,1,5.]); M=Model(L,EA0,e0,np.zeros(3)); E=Exp(L,np.linspace(.4,3.,12),np.arange(12)**2.,3e-3,[1,.8,.5],60,.05,6,[0,1,2]); n=3600
    pat=L.S; Z=np.zeros((n,M.p)); Z[:,:5]=.1*rng.uniform(-1,1,(n,5)); Z[:,5:7]=rng.uniform(-1,1,(n,2)); Y=[]
    for z in Z: Y.append(M.pred(E,z)[0].ravel())
    Y=np.array(Y); s=np.sqrt((Y**2).mean()); Y=Y+.01*s*rng.normal(size=Y.shape); tr=slice(0,3000); te=slice(3000,None); mu=Y[tr].mean(0); V=np.linalg.svd(Y[tr]-mu,full_matrices=False)[2][:20]; F=(Y-mu)@V.T; F/=F[tr].std(0)+1e-12
    T=np.hstack([Z[:,:5]/.0577,Z[:,5:7]/.577]); W=[rng.normal(size=(20,64))/np.sqrt(20),np.zeros(64),rng.normal(size=(64,64))/8,np.zeros(64),np.zeros((64,7)),np.zeros(7)]; m=[0*w for w in W]; v=[0*w for w in W]
    def fw(x,W): a=np.tanh(x@W[0]+W[1]); b=np.tanh(a@W[2]+W[3]); return a,b,b@W[4]+W[5]
    for it in range(6000):
        i=rng.integers(0,3000,128); x,tt=F[i],T[i]; a,b,o=fw(x,W); d=2*(o-tt)/128; gb=d@W[4].T*(1-b*b); ga=gb@W[2].T*(1-a*a); G=[x.T@ga,ga.sum(0),a.T@gb,gb.sum(0),b.T@d,d.sum(0)]; lr=2e-3*.5*(1+np.cos(np.pi*it/6000))
        for k in range(6): m[k]=.9*m[k]+.1*G[k]; v[k]=.999*v[k]+.001*G[k]**2; W[k]=W[k]-lr*m[k]/(1-.9**(it+1))/(np.sqrt(v[k]/(1-.999**(it+1)))+1e-8)
    o=fw(F[te],W)[2]; R2=1-((o-T[te])**2).mean(0)/T[te].var(0); res.append(dict(seed=seed,R2_EA=list(R2[:5]),R2_selfstress=list(R2[5:]),dimK=L.K.shape[1])); save()
print(json.dumps(res,default=float)[:6000])
