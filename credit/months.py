"""Post-assessment delta diagnostics with fixed stratum weights."""
import sys
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from cohorts import load,save,TEST
from geometry import moments,domain
from stability import iut,constraints
def with_strata(cells):
    pooled=cells.sum(0)
    a=np.array(list(map(float,moments(pooled))))
    assert domain(*a)
    obs=np.column_stack([np.arange(7),np.arange(7)>=4])
    cov=np.zeros((4,4))
    for j in (0,1):
        N=pooled[j].sum()
        for v in cells:
            h=v[j]
            n=h.sum();assert n>=2
            diff=obs-h@obs/n
            block=(diff.T*h)@diff/(n-1)
            # Independent check of var(K), cov(K,H), var(H) by cell sums.
            S=sum(int(h[k])*k for k in range(7))
            T=sum(map(int,h[4:]))
            S2=sum(int(h[k])*k*k for k in range(7))
            R=sum(int(h[k])*k for k in range(4,7))
            C=np.array([[n*S2-S*S,n*R-S*T],[n*R-S*T,n*T-T*T]])/(n*(n-1))
            assert np.max(np.abs(C-block))<1.e-12
            cov[2*j:2*j+2,2*j:2*j+2]+=(n/N)**2*block/n
    orig=iut(pooled)
    if len(cells)==1:assert np.max(np.abs(np.array(orig['covariance'])-cov))<1.e-14
    grad=np.stack([np.imag(constraints(a+1.e-20j*u))/1.e-20 for u in np.eye(4)],axis=1)
    se=np.sqrt(np.diag(grad@cov@grad.T))
    value=constraints(a)
    rows=[]
    for old,x,e in zip(orig['diagnostics'],value,se):
        assert e>1.e-15 and abs(x-old['margin'])<1.e-14
        pv=ndtr(-x/e)
        if len(cells)==1:assert abs(pv-old['one_sided_p'])<1.e-12
        rows.append(dict(name=old['name'],margin=x,se=e,one_sided_p=pv))
    return dict(cov=cov,diagnostics=rows,strict=max(r['one_sided_p'] for r in rows[:-2]),
            material=max(r['one_sided_p'] for r in rows),pooled_iid=orig)
def main(source,target):
    target=Path(target);target.mkdir(parents=True)
    raw=load(source)['assessment']
    code='limited_fixed_count'
    for j in TEST:with_strata(np.asarray([raw[j][code]['counts']]))
    out={}
    for name,months in [('all',TEST),('mar_apr',TEST[2:]),('without_2020-01',TEST[1:])]:
        z=np.asarray([raw[m][code]['counts'] for m in months])
        assert np.array_equal(z.sum(0),raw[name][code]['counts'])
        out[name]=w=with_strata(z)
        print(name,w['strict'],w['material'],w['diagnostics'][8],w['pooled_iid']['diagnostics'][8])
    save(target/'fixed_composition.json',out)
if __name__=='__main__':main(*sys.argv[1:3])
