"""Development: integration error of the inversion code against the reference integrator, per model"""
import numpy as np
from ident import *
rng=np.random.default_rng(3)
L=N4(); th=N4_state(L,.03); f0=L.G(np.zeros(2))@th
for lay,g,Hs,fr in(('xy',[1,2e-3],[0,1],[.6*.029,.9*.029,1.1*.029,1.6*.029,.8*1.45,.97*1.45,1.1*1.45]),('x',[1,0],[0],[.8*1.45,.8*1.45+.95*.029,.97*1.45,1.1*1.45])):
    ph=rng.uniform(0,6.28,len(fr))
    for dt,sk in((.1,6),(.05,12),(.025,24)):
        E=Exp(L,fr,ph,6e-4,g,1500,dt,sk,Hs); y,_,U=E.data(th,.02,0,rng); Y=L.sim(th,np.zeros((4,1)),np.zeros((4,1)),E.P,E.g,dt,sk,Hs,f0=f0)[0]; print('N4',lay,dt,np.sqrt(((Y-y)**2).mean(0)/(y**2).mean(0)))
L=N3(); th,t=N3_state(L,rng); f0=L.G(np.zeros(6))@th
for dt,sk in((.05,3),(.025,6)):
    E=Exp(L,np.linspace(.4,4.,16),np.arange(16)**2.,1.5e-4,[1,.5,.2,-.7,1,.1],200,dt,sk,[3,4,5]); y,_,U=E.data(th,.05,0,rng); Y=L.sim(th,np.zeros((10,1)),np.zeros((10,1)),E.P,E.g,dt,sk,E.H,f0=f0)[0]; print('N3',dt,np.sqrt(((Y-y)**2).mean(0)/(y**2).mean(0)))
