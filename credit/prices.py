"""Exact prices on the registered domain and a separate full-support numerical check."""
from fractions import Fraction as F
from itertools import combinations
import warnings
import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from geometry import domain, gates, increment, moments

B=F(2,3)
def value(lines,u):
    return max((1-u)*a-u*b for a,b in lines)
def switches(lines):
    s={F(0),F(1)}
    for (a,b),(c,d) in combinations(lines,2):
        if a+b!=c+d:
            u=(a-c)/(a+b-c-d)
            if 0<u<1 and value(lines,u)==(1-u)*a-u*b:
                s.add(u)
    return s
def likelihood(t):return t/(1+t)
def loss(ref,alt):
    return max(value(ref,t)-value(alt,t) for t in switches(alt))
def bands(m,r):
    # Extremal tail probabilities over the moment class for each threshold.
    return ([(F(1),F(1))]+[(r+max(0,(m-6*r-(j-1)*(1-r))/(4-j)),r+min(1-r,(m-4*r)/j))
            for j in (1,2,3)]+[(r,r),(0,r),(0,r),(0,0)])

def exact(a):
    m,p,n,q=a
    assert domain(*a)
    lam=(p*n-q*m)/(p-q)
    nu=((1-q)*m-(1-p)*n)/(p-q)
    case='A' if nu<4 else 'B' if nu<=6 else 'C' if lam>0 else 'D'
    # Endpoint masses at zero and three in the unreflected
    # (A,B) or reflected (C,D) endpoint representation.
    v,z=((3+p-m)/3,(3+q-n)/3) if case in 'AB' else ((m-6*p)/3,(n-6*q)/3)
    w,h=1-p-v,1-q-z
    V=[(F(0),F(0)),(F(1),F(1)),(p,q)]
    R=V.copy()
    if case!='B':V.append((p+v,q+z))
    if case=='D':V.append((v+B*p,z+B*q))
    if case in 'CD':
        R.extend([(p+v,q+z+B*q),(p+v/(1+B),q+z/(1+B))])
    T=[(F(x[0]),F(y[1])) for x,y in zip(bands(m,p),bands(n,q))]
    priors=switches(V)|switches(R)|switches(T)
    N=F(0)
    M=J=loss(V,R)
    if case in 'AC':
        l,r,u=w/h,v/z,p/q
        assert 0<l<r<u
        early=[(-w/B,h/B),(0,q),(v/B,-z/B)]
        late=[(-v/B,z/B),(p,F(0)),(p,-q)]
        def peak(lines,l,r):
            nodes={l,r}
            for (a,b),(c,d) in combinations(lines,2):
                if b!=d:
                    knot=(c-a)/(b-d)
                    if l<knot<r:nodes.add(knot)
            priors.update(map(likelihood,nodes))
            return max((min(x+y*t for x,y in lines)/(1+t),t) for t in nodes)
        km,s=peak(early,l,r)
        kp,t=peak(late,r,u)
        N=B*km*kp/(km+kp)
        if case=='C':
            first=max(v/(z+(1+B)*q), ((1+B)*w+B*v)/((1+B)*h+B*z))
            cross=w/(h-B*q)
            nodes=[first,s]+([cross] if first<cross<s else [])
            priors.update(map(likelihood,nodes))
            vals=[]
            for k in nodes:
                g=min(x+y*k for x,y in early)
                A=B*g/(1+k)
                D=max(0,(1+B)*g-v+k*z)/(1+k)
                vals.append(A*kp/(kp+D))
            M=vals[0]
            J=max(vals)
    I=J-max(N,M)
    assert 100*I==increment(*a) and I>=0
    prices=dict(N=N,M=M,J=J,I=I,JminusN=J-N,JminusM=J-M,threshold=loss(V,T))
    assert prices['threshold']>=J
    return case,prices,V,sorted(priors)

A=np.array([np.ones(7),np.arange(7),np.arange(7)>=4],float)
def vertices(m,p):
    t=np.array([1,m,p],float)
    points=[]
    for cols in combinations(range(7),3):
        a=A[:,cols]
        if abs(np.linalg.det(a))<1.e-10:continue
        r=np.linalg.solve(a,t)
        if np.min(r)<-1.e-12:continue
        v=np.zeros(7)
        v[list(cols)]=np.maximum(0.,r)
        if not any(max(abs(v-w))<1.e-12 for w in points):points.append(v)
    v=np.array(points)
    assert np.max(abs(v@A.T-t))<1.e-11
    return v

def lp(c,a,b,**kw):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",category=OptimizeWarning,message="Unrecognized options.*")
        r=linprog(c,A_ub=a,b_ub=b,method='highs',
                  options=dict(threads=1,primal_feasibility_tolerance=1.e-10,
                               dual_feasibility_tolerance=1.e-10),**kw)
    if not r.success or np.max(a@r.x-b)>1.e-8:raise ArithmeticError(r.message)
    return r
def finite(a,u):
    # Weighted robust testing programme for exact equality moments.
    m,p,n,q=a
    C=np.column_stack((np.kron(np.eye(2),A),np.zeros((6,7))))
    D=np.column_stack(((1-u)*np.eye(7),-u*np.eye(7),-np.eye(7)))
    rhs=np.array([1,m,p,1,n,q],float)
    r=lp(np.r_[np.zeros(14),np.ones(7)],D,np.zeros(7),A_eq=C,b_eq=rhs)
    assert np.max(abs(C@r.x-rhs))<1.e-8
    return r.fun

def coupled(X,Y,us,vals,order):
    k=len(us)
    d=7*k+1
    rows=[];rhs=[]
    for i,(u,v) in enumerate(zip(us,vals)):
        c=len(X)*len(Y)
        z=np.zeros((c,d))
        z[:,7*i:7*i+7]=(u*Y[None,:,:]-(1-u)*X[:,None,:]).reshape(-1,7)
        z[:,-1]=-1
        rows.append(z)
        rhs.extend([-v]*c)
        if order:
            t=np.zeros((6,d))
            t[:,7*i:7*i+7]=-np.diff(np.eye(7),axis=0)
            rows.append(t)
            rhs.extend([0.]*6)
        if i:
            # Adjacent costs suffice by transitivity.
            t=np.zeros((7,d))
            t[:,7*i-7:7*i]=-np.eye(7)
            t[:,7*i:7*i+7]=np.eye(7)
            rows.append(t)
            rhs.extend([0.]*7)
    return lp(np.r_[np.zeros(d-1),1.],np.vstack(rows),np.asarray(rhs),bounds=(0.,1.)).fun

def lp_check(a,ref,knots,prices):
    X=vertices(*a[:2])
    Y=vertices(*a[2:])
    for j,(x,y) in enumerate(zip(bands(*a[:2]),bands(*a[2:]))):
        assert abs(X[:,j:].sum(1).min()-float(x[0]))<1.e-10
        assert abs(Y[:,j:].sum(1).max()-float(y[1]))<1.e-10
    us=list(map(float,knots))
    vals=[finite(a,u) for u in us]
    numer=dict(N=coupled(X,Y,us,vals,False),J=coupled(X,Y,us,vals,True),
               M=max(coupled(X,Y,[u],[v],True) for u,v in zip(us,vals)))
    err=max(max(abs(val-float(value(ref,u))) for val,u in zip(vals,knots)),
            max(abs(v-float(prices[k])) for k,v in numer.items()))
    assert err<1.e-8,(a,err,numer,prices)
    return dict(probability=numer,max_abs_error=err,knots=list(map(str,knots)),vertices=[len(X),len(Y)])

def report(counts,verify=False):
    a=moments(counts)
    g,_=gates(*a)
    row=dict(counts=counts,moments=list(map(str,a)),decimal=list(map(float,a)),
             signs=list(map(str,g)),gates=list(map(float,g)),case='outside',pp=None)
    if domain(*a):
        case,prices,ref,knots=exact(a)
        row.update(case=case,probability={k:str(v) for k,v in prices.items()},
                   pp={k:float(100*v) for k,v in prices.items()})
        if verify:row['check']=lp_check(a,ref,knots,prices)
    return row
