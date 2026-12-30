"""Two ordering constraints. Array evaluation and an exact four-sign gate on seven levels."""
from fractions import Fraction as F
import numpy as np

def gates(m, p, n, q):
    b = F(2,3) if isinstance(p,F) else 2/3
    x, y = (m-6*p)/3, (n-6*q)/3
    w, W = 1-p-x, 1-q-y
    S, D = w+W, x+y+b*(p+q)
    A, B = p*y-q*x, x*W-y*w
    g = (B-b*q*(1-p), (1-p)*(y+(1+b)*q)-x, A*S-B*D, x*D-A)
    return g, (b,x,y,w,W,S,D,A,B)

def domain(m,p,n,q):
    return (q>0)&(p>q)&(p<1)&(6*p<m)&(6*q<n)&(m<3)&(n<3)&(m>=n)

def increment(m,p,n,q):
    """Percentage points. No value assigned outside the stated domain."""
    ok=domain(m,p,n,q)
    g,(b,x,y,w,W,S,D,A,B) = gates(m,p,n,q)
    g1,g2,g3,g4 = g
    Z = A*(S-b*q)+D*g2
    E = (1+b)*S+b*(x+y)
    R = p*(x+y)*(y+b*q)
    if isinstance(p,F):
        if not ok:
            return None
        if min(g)<=0:
            return F(0)
        return 100*min(b*q*A*g1*g4/(Z*R), b*g2*g3/(Z*E))
    with np.errstate(divide='ignore',invalid='ignore'):
        positive=(g1>0)&(g2>0)&(g3>0)&(g4>0)
        excess=np.minimum(b*q*A*g1*g4/(Z*R),b*g2*g3/(Z*E))
        return np.where(ok,np.where(positive,100*excess,0.),np.nan)

def moments(counts):
    m=[]
    for a in counts:
        assert len(a)==7 and sum(a)>0 and min(a)>=0
        m.extend([F(sum(j*int(x) for j,x in enumerate(a)),int(sum(a))),F(int(sum(a[4:])),int(sum(a)))])
    return tuple(m)

def hist(k,event):
    return [np.bincount(np.asarray(k)[np.asarray(event)==e],minlength=7).tolist() for e in (1,0)]
