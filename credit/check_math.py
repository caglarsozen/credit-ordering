"""Auditable synthetic examples. No use of credit outcomes."""
import numpy as np
from fractions import Fraction as F
from prices import report,exact,lp_check
from geometry import domain,increment,gates,moments

def check():
    a=[[24,0,18,9,3,3,3],[32,0,18,7,1,1,1]]
    b=[[24,18,0,9,3,3,3],[32,18,0,7,1,1,1]]
    r=report(a,True);s=report(b,True)
    assert r['probability']['I']=='19/97100' and s['probability']['I']=='0'
    assert np.abs(np.array(list(map(float,moments(a))))-np.array(list(map(float,moments(b))))-[.3,0,.3,0]).max()<1e-12
    assert gates(*moments(b))[0][0]==-F(1,120)
    print('synthetic paired example',r['pp'],s['pp'])
    tests=[(135,15,120,5),(162,15,120,5),(180,15,120,5),(248,13,65,5),
           (207,19,103,11),(182,10,178,8),(211,15,154,6),(219,12,83,4)]
    for x in tests:
        q=[F(t,100) for t in x]
        assert domain(*q)
        case,costs,V,ts=exact(q)
        ck=lp_check(q,V,ts,costs)
        print('synthetic',x,case,ck['max_abs_error'],costs['I'])
    m,p,n,q=map(F,['1.8','.15','1.2','.05'])
    # G1=0 at the lower transition endpoint.
    m0=6*p+(1-p)*(n-4*q)/(1-q)
    assert gates(m0,p,n,q)[0][0]==0
    assert increment(m0,p,n,q)==0
    assert increment(6*p,p,n,q) is None
    print('exact endpoint, exclusion and full-support LP checks passed')
if __name__=='__main__':check()
