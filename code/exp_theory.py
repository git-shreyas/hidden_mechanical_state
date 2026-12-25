"""Gates G1 to G5, G8 and conditioning of N2, N5. usage: exp_theory.py job"""
import numpy as np, sys, itertools, csv
from hms_core import *; from models import *; from ref_solver import Ref
def out(name,head,rows):
    with open(f'results/{name}.csv','w',newline='') as f: w=csv.writer(f); w.writerow(head); w.writerows(rows)
    print(name); [print(*r) for r in rows[:14]]
job=sys.argv[1]
def excite(L,th,a,g,T,skip=3,H=None,seed=0,cp=-1,D=None,nf=16,safety=.35):
    w=np.sqrt(np.linalg.eigvalsh(L.Kt(np.zeros(L.n),th)/np.sqrt(np.outer(L.M,L.M)))); dt=safety/w[-1]; N=int(T/dt)//skip*skip; ph=np.random.default_rng(seed).uniform(0,6.28,nf)
    P=multisine(np.linspace(.7*w[0],1.1*w[-1],nf),ph,dt,N); return L.sim(th,D[0],D[1],a*P,g,dt,skip,H,cp=cp)
def rk(J):
    s=np.linalg.norm(J,axis=0); sv=np.linalg.svd(J/np.where(s>1e-300,s,1),compute_uv=False) if 0 else np.linalg.svd(J,compute_uv=False); r=int((sv>1e-8*sv[0]).sum()); return r,sv
if job=='G1':
    rows=[]
    for k in range(200):
        rng=np.random.default_rng(50000+k); d=2+k%2; nf=int(rng.integers(1,5)); na=int(rng.integers(2,8)); X=rng.uniform(-2,2,(nf+na,d)); kind=k%4
        if kind==1: X[nf:,-1]=0
        if kind==2: X[nf:]=np.outer(np.linspace(-2,2,na)+.1*rng.normal(size=na),np.ones(d))*.7+.3
        bars=[(i,j) for i,j in itertools.combinations(range(nf+na),2) if i<nf and rng.random()<.85]
        if not bars: bars=[(0,nf)]
        L=Lat(X,bars,range(nf),1.,0.); m=L.m; pred=sum(len(L.anch(f))-np.linalg.matrix_rank(np.array([[1,*L.X[a]] for _,a in L.anch(f)])) for f in range(nf) if L.anch(f))
        J=np.vstack([L.G(.5*rng.normal(size=L.n)) for _ in range(6*m+10)]); sv=np.linalg.svd(J,compute_uv=False); lo=sv[sv<1e-10*sv[0]].size; r=2*m-lo; used=L.FI
        gap=sv[r-1]/max(sv[r] if r<2*m else 0,1e-17*sv[0]); rows.append((k,d,nf,na,kind,m,pred,lo,f'{gap:.2e}',int(pred==lo and gap>=1e4)))
    out('G1_kernel',['case','d','free','anchors','kind','bars','predicted','computed','gap','ok'],rows); print('pass',sum(r[-1] for r in rows),'of',len(rows))
if job=='G2':
    L=N3(); rows=[]; w=L.K@np.array([1.,.6,-.8]); 
    for nm,e0,a in(('taut',2e-3,4e-4),('large bilateral',2e-2,.25)):
        th,t=N3_state(L,e0=e0); EA=th[:10]; wt=w*L.l0; wt*=.75*e0/abs(wt[2:]).max(); t2=t+wt; Lr=[EA*L.l0/(EA+q) for q in(t,t2)]
        rec=[]
        for q in Lr:
            R=Ref(L.X,L.bars,[0,1],1.,.05,EA,q); g=np.array([1,.5,.2,-.7,1,.1]); rec.append(R.newmark(lambda s:a*g*(np.sin(.7*s)+np.sin(1.3*s+1)+.5*np.sin(2.9*s))*min(1,s/5),60,.01,4))
        rows.append((nm,e0,*(np.abs(t2/t-1)[2:].max(),),np.abs(rec[0][0]).max(),min(rec[0][2][:,2:].min(),rec[1][2][:,2:].min()),np.linalg.norm(rec[0][1]-rec[1][1])/np.linalg.norm(rec[0][1]),np.abs(rec[0][2]-rec[1][2]).max()/e0))
        np.savez(f'results/G2_{nm[:4]}.npz',u1=rec[0][0],u2=rec[1][0],a1=rec[0][1],a2=rec[1][1],N1=rec[0][2],N2=rec[1][2])
    out('G2_pairs',['case','prestrain','max rel force change','peak u','min guy tension','rel record diff','max force diff / prestrain'],rows)
if job in('G3','G4'):
    L=N3(); th,t=N3_state(L); D=L.params(th[:10],2e-3); cp=D[0].shape[1]-1; g=np.array([1,.5,.2,-.7,1,.1]); rows=[]
    if job=='G3':
        for a in(1e-6,3e-2):
            for nm,H in(('top-x',[3]),('mid-y',[1]),('top-xyz',[3,4,5]),('mid-xyz',[0,1,2])):
                Y,J,pk=excite(L,th,a,g,200,H=H,cp=cp,D=D); r,sv=rk(J.reshape(-1,cp+1)); rows.append((a,nm,f'{pk:.2e}',cp+1,r,cp+1-r,f'{sv[r-1]/sv[0]:.2e}',f'{sv[r]/sv[0]:.2e}'))
        out('G3_sparse',['load','layout','peak','params','rank','loss','last kept','first dropped'],rows)
    else:
        Y,J,pk=excite(L,th,3e-2,g,200,H=[3],cp=cp,D=D); J=J.reshape(-1,cp+1)/np.sqrt((Y**2).mean()); dt_=(D[1]*L.l0[:,None]-D[0])/2e-3; Kt=(L.K*L.l0[:,None])
        for gs in([2,3,6],[0,2,6],[2,4,6],[2,6]): r,sv=rk(np.vstack([J,dt_[gs]])); rows.append((str(gs),np.linalg.matrix_rank(Kt[gs]),cp+1,r,f'{sv[r-1]/sv[0]:.1e}'))
        out('G4_gauges',['gauges','rank on K','params','rank','last kept'],rows)
if job=='G5':
    L=N4(); base=L.Kt(np.zeros(2),N4_state(L,0.))[0,0]; h=1e-3; th=N4_state(L,.0,base); v=(N4_state(L,h,base)-N4_state(L,-h,base))/(2*h)*.1; Da,Db=v[:4,None],v[4:,None]; rows=[];prev=None
    Kyy=L.Kt(np.zeros(2),th)[1,1]; wy=np.sqrt(Kyy); wx=np.sqrt(base); f1=.8*wx
    for a in 1e-4*2.**np.arange(7):
        dt=.15; N=30000; P=multisine(np.array([f1,f1+.9*wy]),np.array([0,1.]),dt,N); Y,J,pk=L.sim(th,Da,Db,a*wx**2*P,np.array([1.,0]),dt,3,[0],f0=np.zeros(2)); s=np.linalg.norm(J)/np.linalg.norm(Y); rows.append((a,pk,s,np.log2(s/prev) if prev else '')); prev=s
    out('G5_blind',['amplitude','peak u','relative sensitivity to 0.1 H^2 prestress','slope'],rows)
    rows=[]
    for tH in np.linspace(-.1,.1,9):
        th=N4_state(L,tH,base); EA=th[:4]; R=Ref(L.X,L.bars,[0],1.,.02,EA,EA/th[4:]); K=L.Kt(np.zeros(2),th); lc,u=R.path(np.array([0,-1.]),1e-7,1e-4,jump=.002); N=R.fk(u,False)[1]; rows.append((tH,K[0,0],K[1,1],lc,np.abs(EA*L.l0*0+N/EA).max(),np.abs((EA+0*EA)*0+(th[4:]*L.l0-EA)/EA).max()))
    out('N4_family',['t/H2','Kxx','Kyy','critical load','max strain at lc','max prestrain'],rows)
if job=='G8':
    L=N1g(); pat=np.array([1,-1,1,-1,0.]); rows=[]; from scipy.optimize import brentq
    phi={'green':(lambda r:(r**3-r)/2,lambda r:(3*r*r-1)/2),'hencky':(lambda r:np.log(r)/r,lambda r:(1-np.log(r))/r**2)}
    def rest(law,EA,t): f=phi[law][0]; return np.array([l/brentq(lambda r:EA[k]*f(r)-t[k],.8,1.2,xtol=1e-16) for k,l in enumerate(L.l0)])
    def comp(law,EA,Lr,w):
        f,fp=phi[law]; E2=[];L2=[]
        for k,l in enumerate(L.l0):
            t=EA[k]*f(l/Lr[k])+w[k]*l; kk=EA[k]*fp(l/Lr[k])/Lr[k]+w[k]; r=brentq(lambda r:f(r)*l/(r*fp(r))-t/kk,.8,1.2,xtol=1e-16); L2.append(l/r);E2.append(t/f(r) if abs(r-1)>1e-9 else kk*l/r)
        return np.array(E2),np.array(L2)
    g=np.array([1,.8,.5]); f=lambda a:(lambda s:a*g*np.array([np.sin(.9*s),np.sin(1.3*s+.2),np.sin(2.1*s)])*min(1,s/5))
    for law,e0,a in [('green',1e-3,2e-3)]+[('hencky',e,2e-3) for e in(2.5e-4,5e-4,1e-3,2e-3,4e-3)]+[('hencky',1e-3,a) for a in(5e-4,1e-3,4e-3,8e-3)]:
        EA=np.array([1,1,1,1,5.]); t=np.r_[np.full(4,e0),-4*e0*2/L.l0[0]]; La=rest(law,EA,t); w=.75*e0*pat/L.l0; E2,Lb=comp(law,EA,La,w)
        r=[Ref(L.X,L.bars,[0],1.,.05,E,q,law).newmark(f(a),60,.02,2) for E,q in((EA,La),(E2,Lb),(EA,rest(law,EA,t+w*L.l0)))]; n=np.linalg.norm(r[0][1])
        rows.append((law,e0,a,np.abs(r[0][0]).max(),np.linalg.norm(r[0][1]-r[1][1])/n,np.linalg.norm(r[0][1]-r[2][1])/n,100*np.abs(E2/EA-1).max()))
    out('G8_laws',['law','prestrain','load','peak u','rel diff compensated','rel diff EA fixed','EA change %'],rows)
    H=[r for r in rows if r[0]=='hencky']; A=np.array([(r[1],r[4]) for r in H[:5]]); B=np.array(sorted([(r[2],r[4]) for r in H if r[1]==1e-3])); print('slope prestrain',np.polyfit(*np.log(A.T),1)[0],'slope load',np.polyfit(*np.log(B.T),1)[0])
if job in('N2','N5'):
    L={'N2':N2,'N5':N5}[job](); rng=np.random.default_rng(5); EA=1+.2*rng.uniform(-1,1,L.m); e0=1e-3; t=L.S@rng.normal(size=L.S.shape[1]); t*=e0/abs(t).max(); th=np.r_[EA,(EA+t)/L.l0]; D=L.params(EA,e0); cp=D[0].shape[1]-1; q=L.n; rows=[]
    lay={'N2':[('tip-x',[q-2]),('tip-xy',[q-2,q-1]),('4 ch.',[q-6,q-5,q-2,q-1])],'N5':[('top-xyz',[q-3,q-2,q-1]),('4 nodes xyz',[*range(q-3,q),*range(q-9,q-6),*range(24,27),*range(30,33)])]}[job]; g=np.zeros(L.n); g[-3:]=[.6,.8,.3]
    print(job,'bars',L.m,'dof',L.n,'self-stress',L.S.shape[1],'dim K',L.K.shape[1])
    for a in((1e-6,1e-3) if job=='N5' else (1e-6,1e-3,1e-2)):
        for nm,H in lay:
            Y,J,pk=excite(L,th,a,g,250,H=H,cp=cp,D=D,nf=30); J=J.reshape(-1,cp+1)/np.sqrt((Y**2).mean())/.01; r,sv=rk(J); sd=np.sqrt(np.diag(np.linalg.pinv(J.T@J,rcond=1e-16))); m=L.m; rows.append((job,nm,a,f'{pk:.1e}',L.m,L.S.shape[1],L.K.shape[1],cp+1,r,f'{sv[0]/sv[-1]:.1e}',np.median(sd[:m]),sd[:m].max(),np.median(sd[m:cp]),sd[m:cp].max()))
    out(job+'_cond',['model','layout','load','peak','bars','self-stress','dim K','params','rank','cond','sd EA median','sd EA max','sd self-stress median','max'],rows)
