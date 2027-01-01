"""Simulates the limits of the bounds F test with a constant and no trend, next to those of statsmodels. Takes half a minute.
Usage: OPENBLAS_NUM_THREADS=1 python3 bounds_limits.py"""
import numpy as np, sys
from concurrent.futures import ProcessPoolExecutor
def block(a):
    k,i1,seed,R=a; g=np.random.default_rng(seed); T=1000; e=g.standard_normal((R,T,k+1)).astype(np.float64)
    y=np.cumsum(e[:,:,0],1); x=np.cumsum(e[:,:,1:],1) if i1 else e[:,:,1:]
    d=e[:,1:,0]; Z=np.concatenate([y[:,:-1,None],x[:,:-1]],2)
    Z=Z-Z.mean(1,keepdims=True); d=d-d.mean(1,keepdims=True)
    A=np.einsum('rti,rtj->rij',Z,Z); b=np.einsum('rti,rt->ri',Z,d); c=np.linalg.solve(A,b[:,:,None])[:,:,0]
    ess=(b*c).sum(1); rss=(d*d).sum(1)-ess; return ess/(k+1)/(rss/(T-1-k-2))
if __name__=="__main__":
    from statsmodels.tsa.ardl.pss_critical_values import crit_vals, crit_percentiles
    print(crit_percentiles)
    with ProcessPoolExecutor(6) as p:
        for k in (1,2,3,5,8):
            for i1 in (False,True):
                F=np.concatenate(list(p.map(block,[(k,i1,1000*k+10*i+i1,500) for i in range(80)])))
                print(k,i1,np.round(np.quantile(F,[.9,.95,.99]),2),np.round(crit_vals[(k,3,i1)][:3],2),flush=True)
