"""All figures from stored results. usage: figures.py [name ...]"""
import numpy as np, csv, json, glob, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from models import *; from hms_core import *
B,O,G,V='#257de0','#f47230','#00b894','#6a4ce2'; INK,MUT,GR='#0b0b0b','#52514e','#e1e0d9'
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','STIXGeneral'],'mathtext.fontset':'stix','font.size':8,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':MUT,'axes.linewidth':.6,'xtick.color':MUT,'ytick.color':MUT,'axes.labelcolor':INK,'lines.linewidth':1.4,'legend.frameon':False,'pdf.fonttype':42,'svg.fonttype':'none','axes.grid':True,'grid.color':GR,'grid.linewidth':.4,'axes.axisbelow':True})
def save(f,n): [f.savefig(f'figures/{n}.{e}',dpi=600 if e=='png' else None,bbox_inches='tight',pad_inches=.03) for e in('pdf','svg','png')]; plt.close(f)
def rd(n): R=list(csv.reader(open(f'results/{n}.csv'))); return R[0],R[1:]
def raw(j): return [r for s in range(1,21) for r in json.load(open(f'results/raw/{j}_{s}.json'))]
num=lambda R,k:np.array([np.nan if r[k] is None else r[k] for r in R],float)
def tag(a,s,x=-.02,y=1.04): (a.text2D if hasattr(a,'text2D') else a.text)(x,y,s,transform=a.transAxes,fontweight='bold',fontsize=9,ha='right')
def models():
    f=plt.figure(figsize=(7.1,2.5)); L1,L3,L4,L5=N1g(),N3(),N4(),N5()
    def d3(k,L,t,el=14,az=-62):
        a=f.add_subplot(1,4,k,projection='3d'); 
        for i,j in L.bars:
            anc=(L.FI[i]<0)!=(L.FI[j]<0); a.plot(*np.array([L.X[i],L.X[j]]).T,color=B if anc else MUT,lw=1.1 if L.m<40 else .6)
        fr=L.FI>=0; a.scatter(*L.X[fr].T,s=14 if L.m<40 else 4,color=INK,depthshade=False,zorder=5); a.scatter(*L.X[~fr].T,s=20,marker='s',color='w',edgecolor=INK,depthshade=False,zorder=5); a.set_axis_off(); a.view_init(el,az); a.set_title(t,fontsize=8,y=.96 if L.m<40 else 1.03); e=np.ptp(L.X,0); a.set_box_aspect(e+1e-9,zoom=1.25 if L.m<40 else .92); return a
    d3(1,L1,'(a) N1, guyed node\n5 bars, dim $K=2$'); a=d3(2,L3,'(b) N3, guyed pole\n10 bars, dim $K=3$'); 
    a=f.add_subplot(1,4,3); 
    for i,j in L4.bars: a.plot(*np.array([L4.X[i],L4.X[j]]).T,color=B,lw=1.6 if L4.X[j,1]<0 else .9)
    a.scatter(*L4.X[0],s=16,color=INK,zorder=5); a.scatter(*L4.X[1:].T,s=22,marker='s',color='w',edgecolor=INK,zorder=5); a.annotate('',(0,-.011),(0,-.001),arrowprops=dict(arrowstyle='->',color=INK,lw=.9)); a.text(.05,-.012,'load',fontsize=7); a.set_xlim(-1.15,1.15); a.set_ylim(-.034,.034); a.set_axis_off(); a.set_title('(c) N4, shallow node\n4 bars, dim $K=1$',fontsize=8,y=.96); a.text(0,-.031,'height enlarged about 37 times',ha='center',fontsize=7,color=MUT)
    d3(4,L5,'(d) N5, tower\n102 bars, dim $K=0$',10,-55); f.subplots_adjust(wspace=.02,left=0,right=1); save(f,'fig_models')
def nets():
    """architecture of the two networks, as coded in baselines.pinn and exp_id.py (AMO)"""
    from matplotlib.patches import FancyBboxPatch
    f,a=plt.subplots(1,2,figsize=(7.1,2.55),gridspec_kw=dict(wspace=.04,width_ratios=[1.12,1])); LG='#f3f2ee'; LV='#e4defb'; LO='#fde3d6'
    def dot(q,x,y,c,s='',r=.27): q.add_patch(plt.Circle((x,y),r,fc=c,ec=MUT,lw=.6,zorder=3)); q.text(x,y-.01,s,ha='center',va='center',fontsize=6.5,zorder=4)
    def fan(q,x0,Y0,x1,Y1,r0=.27,r1=.27): [q.plot([x0+r0,x1-r1],[u,v],color='#b9b7ae',lw=.4,zorder=1) for u in Y0 for v in Y1]
    def box(q,x,y,w,h,c,t,s): q.add_patch(FancyBboxPatch((x,y-h/2),w,h,boxstyle='round,pad=0,rounding_size=.1',fc=c,ec=MUT,lw=.6,zorder=3)); q.text(x+w/2,y+.17,t,ha='center',va='center',fontsize=7.5,zorder=4); q.text(x+w/2,y-.2,s,ha='center',va='center',fontsize=6.5,color=MUT,zorder=4)
    def arr(q,p,r): q.annotate('',r,p,arrowprops=dict(arrowstyle='->',color=INK,lw=.7,shrinkA=0,shrinkB=0))
    def dots(q,x,y): q.plot([x]*3,[y-.17,y,y+.17],'.',ms=1.8,color=MUT)
    for q,w in zip(a,(10.2,9.35)): q.set_xlim(0,w); q.set_ylim(-.1,6.35); q.set_aspect('equal'); q.set_axis_off()
    q=a[0]; Ys=[4.9,4.1,3.3,1.7]; Yu=[4.7,3.9,2.0]; hd=lambda q,x,t: q.text(x,5.6,t,ha='center',va='center',fontsize=7.5)
    hd(q,.5,'time'); hd(q,2.4,'130 sine\nunits'); hd(q,4.5,'6 outputs,\ndisplacement'); hd(q,8.1,'loss terms'); fan(q,.5,[3.3],2.4,Ys); fan(q,2.4,Ys,4.5,Yu)
    dot(q,.5,3.3,LG,'$t$'); [dot(q,2.4,y,LV,'sin') for y in Ys]; [dot(q,4.5,y,LG,s) for y,s in zip(Yu,('$u_1$','$u_2$','$u_6$'))]; dots(q,2.4,2.5); dots(q,4.5,2.95)
    q.plot([4.95,5.45],[3.3,3.3],color=INK,lw=.7); q.plot([5.45,5.45],[2.0,4.6],color=INK,lw=.7); [arr(q,(5.45,y),(6.05,y)) for y in(4.6,3.3,2.0)]
    box(q,6.1,4.6,4,.95,LG,'data misfit','three accelerations'); box(q,6.1,3.3,4,.95,LG,'initial conditions','at rest'); box(q,6.1,2.0,4,.95,LG,r'$\lambda\,\times$ physics residual','at 700 instants')
    arr(q,(8.1,1.0),(8.1,1.5)); box(q,5.3,.5,4.8,.95,LV,'15 structural parameters','10 stiffness, 4 self-stress, 1 damping')
    q=a[1]; Y3=[4.7,3.9,2.0]; hd(q,.85,'record'); hd(q,2.75,'20 principal\ncomponents'); hd(q,4.55,'64 tanh\nunits'); hd(q,6.0,'64 tanh\nunits'); hd(q,8.1,'7 outputs')
    box(q,.1,3.3,1.5,.95,LG,'motion','1 % noise'); arr(q,(1.65,3.3),(2.35,3.3)); fan(q,2.75,Y3,4.55,Y3); fan(q,4.55,Y3,6.0,Y3); fan(q,6.0,Y3,6.95,[4.3,2.3],r1=0)
    for x,c in((2.75,LG),(4.55,LV),(6.0,LV)): [dot(q,x,y,c) for y in Y3]; dots(q,x,2.95)
    box(q,6.95,4.3,2.3,.95,LG,'5 stiffnesses','axial, $EA$'); box(q,6.95,2.3,2.3,.95,LO,'2 self-stresses','both in $K$')
    a[0].text(0,6.1,'(a)',fontweight='bold',fontsize=9); a[1].text(0,6.1,'(b)',fontweight='bold',fontsize=9); save(f,'fig_nets')
def pair():
    z=np.load('results/G2_larg.npz'); z1=np.load('results/G2_taut_amended.npz'); f,a=plt.subplots(1,3,figsize=(7.1,1.95),gridspec_kw=dict(width_ratios=[1.1,1.3,1.3],wspace=.42)); t=np.arange(len(z['a1']))*.04
    n1,n2=z1['N1'][0]/2e-3,z1['N2'][0]/2e-3; x=np.arange(8); a[0].bar(x-.2,n1[2:],.36,color=B,label='state 1'); a[0].bar(x+.2,n2[2:],.36,color=O,label='state 2'); a[0].set_xticks(x,[str(k+1) for k in x]); a[0].set_xlabel('guy'); a[0].set_ylabel('initial force / $e_0EA$'); a[0].legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,1.2)); a[0].grid(axis='x',visible=False)
    a[1].plot(t,z['a1'][:,3],color=B,lw=1.6,label='state 1'); a[1].plot(t,z['a2'][:,3],color=O,lw=.8,ls=(0,(4,3)),label='state 2'); a[1].set_xlim(0,60); a[1].set_xlabel('time'); a[1].set_ylabel('top acceleration, $x$'); a[1].legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,1.2))
    for q,c,l in((z1,G,'taut guys'),(z,V,'large motion')): a[2].semilogy(t[1:],np.maximum(np.abs(q['a1']-q['a2']).max(1)[1:]/np.abs(q['a1']).max(),1e-18),color=c,lw=.7,label=l)
    a[2].semilogy(t[1:],np.abs(z['N1']-z['N2'])[1:].max(1)/np.abs(z['N1']).max(),color=INK,lw=.7,label='guy force, large motion'); a[2].set_ylim(1e-17,10); a[2].set_yticks([1e-15,1e-10,1e-5,1]); a[2].set_xlabel('time'); a[2].set_ylabel('relative difference'); a[2].legend(loc='center right',bbox_to_anchor=(1.03,.66),borderpad=0,labelspacing=.2); a[2].set_xlim(0,60)
    [tag(q,s,-.08,1.06) for q,s in zip(a,['(a)','(b)','(c)'])]; save(f,'fig_pair')
def rank():
    L=N3(); th,t=N3_state(L); D=L.params(th[:10],2e-3); cp=D[0].shape[1]-1; g=np.array([1,.5,.2,-.7,1,.1]); f,a=plt.subplots(1,2,figsize=(3.45,1.95),gridspec_kw=dict(wspace=.5)); w=np.sqrt(np.linalg.eigvalsh(L.Kt(np.zeros(6),th))); dt=.35/w[-1]; N=int(200/dt)//3*3; P=multisine(np.linspace(.7*w[0],1.1*w[-1],16),np.random.default_rng(0).uniform(0,6.28,16),dt,N); rows=[]
    for amp,c,m,l in((1e-6,B,'o','small motion'),(3e-2,O,'s','large motion')):
        Y,J,pk=L.sim(th,*D,amp*P,g,dt,3,[3],cp=cp); J=J.reshape(-1,cp+1)/np.sqrt((Y**2).mean()); s=np.linalg.svd(J,compute_uv=False); s=np.maximum(s/s[0],1e-17); a[0].semilogy(range(1,16),s,m,ms=4,color=c,label=l); rows.append(s)
    T=(D[1]*L.l0[:,None]-D[0])/2e-3; s=np.linalg.svd(np.vstack([J,T[[2,3,6]]]),compute_uv=False); a[0].semilogy(range(1,16),s/s[0],'^',ms=4,color=G,label='large + 3 gauges'); rows.append(s/s[0]); np.savetxt('results/fig_rank.csv',np.array(rows).T,delimiter=',',header='small,large,large+gauges'); a[0].set_xlabel('index'); a[0].set_ylabel('singular value (rel.)'); a[0].legend(loc='lower left',handletextpad=.1,borderpad=0,fontsize=6.3); a[0].set_ylim(1e-20,5); a[0].set_yticks([1e-15,1e-10,1e-5,1])
    R=[r for r in rd('G8_laws')[1] if r[0]=='hencky']; A=sorted([(float(r[1]),float(r[5]),float(r[4])) for r in R[:5]]); A=np.array(A); a[1].loglog(A[:,0],A[:,1],'s-',ms=4,color=O,label='$EA$ kept'); a[1].loglog(A[:,0],A[:,2],'o-',ms=4,color=B,label='compensated'); a[1].set_xlabel('prestrain ($10^{-3}$)'); a[1].set_xticks(A[:,0],['0.25','0.5','1','2','4']); a[1].minorticks_off(); a[1].set_ylabel('record difference (rel.)'); a[1].set_ylim(1e-8,3e-1); a[1].legend(loc='upper left',borderpad=0,fontsize=6.3); [tag(q,s,-.1,1.05) for q,s in zip(a,['(a)','(b)'])]; save(f,'fig_rank')
def blind():
    f,a=plt.subplots(1,2,figsize=(3.45,1.9),gridspec_kw=dict(wspace=.55)); R=np.array(rd('G5_blind')[1])[:,:3].astype(float); a[0].loglog(R[:,0]*1e4,R[:,2],'o-',ms=4,color=B); q=R[:5,0]*1e4; a[0].loglog(q,R[0,2]*(q/q[0])**2*.35,color=MUT,lw=.8,ls='--'); a[0].text(4.6,3.2e-7,'slope 2',fontsize=7,color=MUT); a[0].set_xticks([1,10],['1','10']); a[0].set_xlabel('load amplitude ($10^{-4}$)'); a[0].set_ylabel('relative record change'); R=np.array(rd('N4_family')[1]).astype(float); a[1].plot(R[:,0],R[:,3]*1e6,'o-',ms=4,color=O); a[1].set_ylim(0,6.5); a[1].set_xlabel('prestress $t/(EA\\,H^2)$'); a[1].set_ylabel('critical load ($10^{-6}EA$)'); [tag(z,s,-.1,1.05) for z,s in zip(a,['(a)','(b)'])]; save(f,'fig_blind')
def cert():
    R=raw('AMN4'); R3=raw('AMN3'); f,a=plt.subplots(1,2,figsize=(7.1,2.25),gridspec_kw=dict(wspace=.2,width_ratios=[1.35,1])); rng=np.random.default_rng(0)
    for k,(l,nz,tl) in enumerate([('xy',.003,'0.3 %'),('xy',.01,'1 %'),('xy',.03,'3 %'),('xy, mass +1 %',.01,'1 %, mass\n+1 % off'),('xy, mass -1 %',.01,'1 %, mass\n$-$1 % off'),('x only',.01,'1 %, $x$\nsensor only')]):
        r=[q for q in R if q['layout']==l and q['noise']==nz]; x=num(r,'cert')/num(r,'lc'); y=num(r,'lc_hat')/num(r,'lc'); j=rng.uniform(-.1,.1,len(r)); a[0].plot(k-.17+j,np.clip(y,None,1.55),'s',ms=3,color=O,alpha=.75,mec='w',mew=.3,label='estimate' if k==0 else None)
        if np.isfinite(x).any(): a[0].plot(k+.17+j,x,'o',ms=3.4,color=B,mec='w',mew=.3,label='certificate' if k==0 else None)
        else: a[0].text(k,.14,'no\ncertificate',fontsize=7,ha='center')
        if (y>1.55).any(): a[0].text(k-.17,1.6,f'{(y>1.55).sum()} above',fontsize=6.5,ha='center',color=MUT)
    a[0].axhline(1,color=INK,lw=.7); a[0].set_xlim(-.5,5.6); a[0].set_xticks(range(6),['0.3 %','1 %','3 %','1 %, mass\n+1 % off','1 %, mass\n$-$1 % off','1 %, one\nsensor']); a[0].set_ylim(0,1.7); a[0].set_ylabel('critical load / true value'); a[0].legend(loc='lower left',ncol=2,bbox_to_anchor=(0,.0)); a[0].grid(axis='x',visible=False)
    r=[q for q in R3 if q['case']=='gauges']; o=np.argsort(num(r,'event')); ev=num(r,'event')[o]*1e3; c=num(r,'cert')[o]*1e3; x=np.arange(1,21); a[1].vlines(x,np.nan_to_num(c),ev,color=GR,lw=1.5); a[1].plot(x,ev,'s',ms=4,color=O,label='first guy slackens (reference solver)'); a[1].plot(x,c,'o',ms=4,color=B,label='certified with 3 gauges'); a[1].set_ylim(0,6.2); a[1].set_xticks([1,5,10,15,20]); a[1].set_xlabel('structure, sorted'); a[1].set_ylabel('lateral load ($10^{-3}EA$)'); a[1].legend(loc='upper left',borderpad=0); [tag(z,s,-.06,1.03) for z,s in zip(a,['(a)','(b)'])]; save(f,'fig_cert')
def est():
    R=raw('EST'); M=['projected','all bars free','linearised','network, weight 0.1','network, weight 1','network, weight 10']; f,a=plt.subplots(figsize=(3.45,2.3)); rng=np.random.default_rng(1)
    for k,m in enumerate(M):
        r=[q for q in R if q['method']==m and q['start']==0]
        for d,key,c,s,l in((-.16,'err_t_visible',B,'o','visible part'),(.16,'err_t_hidden',O,'s','part in $K$')): v=num(r,key); a.plot(v,k+d+rng.uniform(-.07,.07,len(v)),s,ms=3,color=c,mec='w',mew=.3,label=l if k==0 else None); a.plot([np.median(v)]*2,[k+d-.15,k+d+.15],color=INK,lw=1.2)
    a.set_xscale('log'); a.set_yticks(range(6),['shooting,\nequilibrium imposed','shooting,\nall bars free','linearised model','network, $\\lambda=0.1$','network, $\\lambda=1$','network, $\\lambda=10$']); a.invert_yaxis(); a.set_xlabel('force error / $e_0EA$'); a.legend(ncol=2,loc='upper center',bbox_to_anchor=(.4,1.15)); a.grid(axis='y',visible=False); save(f,'fig_est')
def offset():
    R=np.array(rd('offset')[1]).astype(float)[1:]; f,a=plt.subplots(figsize=(3.45,1.75)); a.semilogy(R[:,0]/2*100,R[:,4],'s-',ms=4,color=O,label='all other parameters known'); a.semilogy(R[:,0]/2*100,R[:,6],'o-',ms=4,color=B,label='every $EA$ unknown'); a.set_ylim(5e-6,3e-2); a.set_xlabel('half-width of the mast head / mast height (%)'); a.set_ylabel('relative record change'); a.legend(ncol=2,loc='upper center',borderpad=0); save(f,'fig_offset')
def ml():
    """additional machine-learning runs (exp_ml_extra.py): training history, effect of gauges, amortised network"""
    P=[json.load(open(f'results/raw_ml/PINN_{s}.json')) for s in range(1,21)]; A=[json.load(open(f'results/raw_ml/AMO_{s}.json')) for s in range(1,21)]; f=plt.figure(figsize=(7.1,1.95)); ax=[f.add_axes(p) for p in([.055,.2,.17,.68],[.3,.2,.2,.68],[.635,.2,.15,.68],[.855,.2,.14,.68])]; it=np.arange(121)
    def H(k,c):
        o=[]
        for p in P: h=np.array(p[k]['hist'])[:,c]; o.append(np.r_[h,np.full(121-len(h),h[-1])][:121])
        return np.array(o)
    def band(a,v,c,ls='-',fill=True):
        if fill: a.fill_between(it,np.quantile(v,.25,0),np.quantile(v,.75,0),color=c,alpha=.18,lw=0)
        a.plot(it,np.median(v,0),color=c,ls=ls)
    a=ax[0]; band(a,H('network, none',1),INK); a.axhline(1,color=MUT,lw=.6,ls=':'); a.text(118,1.25,'noise level',ha='right',fontsize=7,color=MUT); a.set_yscale('log'); a.set_xlabel('training iteration'); a.set_ylabel('data misfit'); a.set_xlim(0,120); tag(a,'(a)',-.2)
    a=ax[1]; band(a,H('network, none',3),O); band(a,H('network, gauges',3),G); band(a,H('network, none',2),B,(0,(2,1.5)),False); a.set_yscale('log'); a.set_xlabel('training iteration'); a.set_ylabel('force error / $e_0EA$'); a.set_xlim(0,120); a.set_ylim(1.5e-2,40)
    for y,t in((11,'part in $K$, no gauges'),(.5,'part in $K$, three gauges (green)'),(.2,'visible part (blue, dashed)')): a.text(118,y,t,ha='right',fontsize=6.5,color=INK)
    tag(a,'(b)',-.2)
    a=ax[2]; rng=np.random.default_rng(1); lab=[]
    for k,(m,n) in enumerate((('network','none'),('network','gauges'),('shooting','none'),('shooting','gauges'))):
        v=np.array([p[f'{m}, {n}']['err'][1] for p in P]); ok=np.array([p[f'{m}, {n}']['cost']<=1.1 for p in P]); y=k+rng.uniform(-.14,.14,20); c=O if n=='none' else G
        a.plot(v[ok],y[ok],'o',ms=3,color=c,mec='w',mew=.3); a.plot(v[~ok],y[~ok],'o',ms=3,mfc='w',mec=c,mew=.6); a.plot([np.median(v)]*2,[k-.3,k+.3],color=INK,lw=1.2); lab.append(f'{m},\n'+('no gauges' if n=='none' else 'three gauges'))
    a.set_xscale('log'); a.set_yticks(range(4),lab); a.invert_yaxis(); a.set_xlabel('force error in $K$ / $e_0EA$'); a.grid(axis='y',visible=False); tag(a,'(c)',-.75)
    a=ax[3]; t=np.array(A[0]['true'])[:,5]*.577; a.plot(t,np.array(A[0]['pred_none'])[:,5]*.577,'o',ms=1.6,color=O,mec='none',alpha=.7); a.plot(t,np.array(A[0]['pred_gauges'])[:,5]*.577,'o',ms=1.6,color=G,mec='none',alpha=.7); a.plot([-1,1],[-1,1],color=MUT,lw=.6); a.set_xlabel('true amplitude in $K$'); a.set_ylabel('network output'); a.set_xlim(-1.05,1.05); a.set_ylim(-1.3,1.3)
    a.plot([],[],'o',ms=3,color=O,label='no gauges'); a.plot([],[],'o',ms=3,color=G,label='two gauges'); a.legend(loc='lower center',bbox_to_anchor=(.5,.97),ncol=2,handletextpad=0,columnspacing=.4,borderpad=0,fontsize=6.5); tag(a,'(d)',-.3,1.12)
    save(f,'fig_ml')
def flow():
    """flow charts of Algorithms 1 (certificate) and 2 (pipeline)"""
    from matplotlib.patches import FancyBboxPatch
    f=plt.figure(figsize=(7.1,3.55)); a=f.add_axes([0,0,1,1]); a.set_xlim(0,142); a.set_ylim(0,71); a.set_axis_off(); h,g=8.,3.4; ys=[59.5-k*(h+g) for k in range(6)]
    def box(x,w,y,t,sub,new=False): a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=1',fc='#efecfd' if new else 'w',ec=V if new else MUT,lw=.9 if new else .6)); a.text(x+w/2,y+h*.66,t,ha='center',va='center',fontsize=7.5,fontweight='bold',color=INK); a.text(x+w/2,y+h*.27,sub,ha='center',va='center',fontsize=6.5,color=MUT)
    def arr(p,q,head=True): a.annotate('',q,p,arrowprops=dict(arrowstyle='-|>' if head else '-',color=INK,lw=.7,shrinkA=0,shrinkB=0,mutation_scale=6))
    def path(P):
        for p,q in zip(P[:-2],P[1:-1]): a.plot(*zip(p,q),color=INK,lw=.7,solid_capstyle='round')
        arr(P[-2],P[-1])
    x,w=6,48; c=x+w/2
    for y,(t,sub,n) in zip(ys,(('Build the model','geometry, anchors, masses, sensors',0),('Count the hidden patterns','$\\dim\\,K$ from the anchor positions, no data',1),('Fit the record','simulate, compare, Levenberg–Marquardt step',0),('Misfit at most 1.1?','yes: continue',0),('Build the confidence set','95 % ellipsoid, unbounded along $K$',0),('Certify the load','chart (b)',1))): box(x,w,y,t,sub,n)
    for k in range(5): arr((c,ys[k]),(c,ys[k+1]+h))
    path([(x+w,ys[3]+h/2),(x+w+5,ys[3]+h/2),(x+w+5,ys[2]+h/2),(x+w,ys[2]+h/2)]); a.text(x+w+6,ys[3]+h+g/2,'no: new starting\npoint (up to 12)',fontsize=6.5,va='center',color=MUT); a.text(1,68.5,'(a)',fontweight='bold',fontsize=9)
    x,w=83,44; c=x+w/2
    for y,(t,sub,n) in zip(ys,(('Start at rest, zero load','identified state and confidence set',0),('Tangent stiffness positive?','identified state at the current load',0),('Bound the change over the set','relative change $\\eta_j<1$?',1),('Find the guaranteed ball','room for every state? guys taut?',1),('Raise the load one step','balls must overlap, else halve the step',0),('Certified load','last load reached',1))): box(x,w,y,t,sub,n)
    for k in range(4): arr((c,ys[k]),(c,ys[k+1]+h))
    path([(x,ys[4]+h/2),(x-5,ys[4]+h/2),(x-5,ys[1]+h/2),(x,ys[1]+h/2)]); a.text(x-6,ys[2]+h+g/2,'repeat',fontsize=6.5,ha='right',va='center',color=MUT)
    for k in(1,2,3): a.plot([x+w,x+w+5],[ys[k]+h/2]*2,color=INK,lw=.7)
    path([(x+w+5,ys[1]+h/2),(x+w+5,ys[5]+h/2),(x+w,ys[5]+h/2)]); a.text(x+w+6,ys[3]+h/2,'no:\nstop',fontsize=6.5,va='center',color=MUT); a.text(72,68.5,'(b)',fontweight='bold',fontsize=9)
    save(f,'fig_flow')
if __name__=='__main__':
    for n in sys.argv[1:]: globals()[n]()
