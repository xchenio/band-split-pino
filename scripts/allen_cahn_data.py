"""Registered 12-mode periodic initial conditions and exact reaction flow."""
import numpy as np
PARAMS=dict(n=256,dt=.001,final_time=.5,nu=.01,rho=5.,length=2.,seed=2026092904,modes=12)


def initial(ids,n=256):
    grid=np.arange(n)*2/n
    out=[]
    for i in ids:
        rng=np.random.default_rng(np.random.SeedSequence([PARAMS['seed'],int(i)]))
        k=np.arange(1,13);a=rng.normal(size=12)/k**1.5;b=rng.normal(size=12)/k**1.5
        a*=.35;b*=.35
        out.append(rng.uniform(-.4,.4)+np.cos(np.pi*grid[:,None]*k)@a+np.sin(np.pi*grid[:,None]*k)@b)
    return np.array(out)


def reaction(u,h,rho=5.):
    return u*np.exp(rho*h)/np.sqrt(1+u*u*np.expm1(2*rho*h))
