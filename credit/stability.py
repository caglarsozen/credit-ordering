"""Fixed-rule conditional diagnostics, simultaneous boxes and paired resampling."""
import math
from fractions import Fraction as F
import numpy as np
from scipy.stats import beta as beta_law
from scipy.special import ndtr
from geometry import increment,domain,gates,moments,hist

def block(h):
    """Integer-only enumeration of the strict and material sets at fixed margins."""
    P,Q=map(sum,h)
    a,b=sum(h[0][4:]),sum(h[1][4:])
    s,t=[sum(i*j for i,j in enumerate(r)) for r in h]
    C=3*P*Q
    p=3*a*Q
    q=3*b*P
    y=(t-6*b)*P
    W=C-q-y
    if not(0<q<p<C and 6*b<t<3*Q):return None
    positive=[];material=[]
    low=max(6*a+1,(P*t+Q-1)//Q)
    for j in range(low,3*P):
        x=(j-6*a)*Q
        w=C-x-p
        B=x*W-y*w
        g1=B-(2*q//3)*(C-p)
        g2=q*w-g1
        if g1<=0 or g2<=0:continue
        A=p*y-q*x
        S=w+W;D=x+y+2*(p+q)//3
        g3=A*S-B*D
        g4=x*D-A
        if g3<=0 or g4<=0:continue
        positive.append(j)
        Z=A*(S-2*q//3)+D*g2
        E=(5*S+2*(x+y))//3
        R=p*(x+y)*(y+2*q//3)
        assert E*3==5*S+2*(x+y) and min(A,Z,E,R)>0
        if (20000*q*A*g1*g4>=3*C*Z*R and 20000*g2*g3>=3*C*Z*E):material.append(j)
    def segment(v,delta):
        if not v:return None
        assert v==list(range(v[0],v[-1]+1))
        for j in set([v[0]-1,v[0],v[-1],v[-1]+1,s]):
            d=increment(F(j,P),F(a,P),F(t,Q),F(b,Q))
            expected=d is not None and (d>0 if not delta else d>=delta)
            assert (j in v)==expected
        return dict(first=v[0],last=v[-1],distance=max(0,v[0]-s,s-v[-1]),
                    to_leave=min(s-v[0]+1,v[-1]-s+1) if s in v else 0)
    return dict(total=s,sizes=[P,Q],upper=[a,b],other_total=t,strict=segment(positive,0),
                material=segment(material,F(1,100)))

def clopper(h):
    a=.05/28
    return np.array([[(0 if k==0 else beta_law.ppf(a,k,sum(row)-k+1),
                       1 if k==sum(row) else beta_law.isf(a,k+1,sum(row)-k))
                      for k in row] for row in h])
def constraints(z):
    m,p,n,q=z
    g,(b,x,y,w,W,S,D,A,B)=gates(m,p,n,q)
    g1,g2,g3,g4=g
    Z=A*(S-b*q)+D*g2
    E=(1+b)*S+b*(x+y)
    R=p*(x+y)*(y+b*q)
    gap=.0001
    return np.asarray([q,p-q,1-p,m-6*p,n-6*q,3-m,3-n,m-n,*g,
                       b*q*A*g1*g4-gap*Z*R,b*g2*g3-gap*Z*E])
def iut(h):
    z=np.array(list(map(float,moments(h))))
    T=np.column_stack((np.arange(7),np.arange(7)>=4))
    cov=np.zeros((4,4))
    for j,g in enumerate(h):
        n=sum(g);d=T-z[j*2:j*2+2]
        cov[j*2:j*2+2,j*2:j*2+2]=d.T@(np.asarray(g)[:,None]*d)/(n*(n-1))
    values=constraints(z)
    J=np.stack([constraints(z+1.e-20j*u).imag/1.e-20 for u in np.eye(4)],axis=1)
    diff=np.stack([(constraints(z+1.e-6*u)-constraints(z-1.e-6*u))/2.e-6 for u in np.eye(4)],axis=1)
    error=np.max(np.abs(J-diff))
    assert error<1.e-8
    se=np.sqrt(np.maximum(0,(J@cov*J).sum(1)))
    names=['q','p-q','1-p','m-6p','n-6q','3-m','3-n','m-n','G1','G2','G3','G4','U-tol','V-tol']
    metrics=[];ps=[]
    for n,x,s in zip(names,values,se):
        regular=bool(s>1.e-15)
        score=float(x/s) if regular else None
        pv=float(ndtr(-score)) if regular else 1.
        ps.append(pv)
        metrics.append(dict(name=n,margin=x,conditional_se=s,regular=regular,z=score,one_sided_p=pv))
    return dict(covariance=cov,diagnostics=metrics,gradient_check=error,
                strict_max_p=max(ps[:-2]),material_max_p=max(ps))

def simulations(H):
    n=H.sum(2)
    mo=(H@np.arange(7))/n
    tail=H[:,:,4:].sum(axis=2)/n
    a=mo[:,0],tail[:,0],mo[:,1],tail[:,1]
    v=increment(*a)
    # Resolve ties in signs, domain and tolerance by exact arithmetic.
    near=np.min(np.abs(np.stack(gates(*a)[0],axis=1)),axis=1)<1.e-12
    near|=np.abs(v-.01)<1.e-10
    for z in (a[1]-a[3],a[0]-6*a[1],a[2]-6*a[3],a[0]-a[2],3-a[0],3-a[2]):
        near|=np.abs(z)<1.e-12
    for i in np.flatnonzero(near):
        x=increment(*moments(H[i].tolist()))
        v[i]=np.nan if x is None else float(x)
    return v

def frequencies(v):
    n=len(v)
    probability=float(np.mean(v))
    return dict(n=int(np.sum(v)),denominator=n,fraction=probability,mcse=math.sqrt(probability*(1-probability)/n))
def resample(grades,y,seed_rng,reps=1999):
    names=list(grades)
    keys=np.column_stack([grades[k] for k in names])
    # The multinomial is over JOINT grade profiles. Each resample is paired.
    cubes=[]
    for e in (1,0):
        idx=keys[y==e]
        codes,count=np.unique(idx,axis=0,return_counts=True)
        draws=seed_rng.multinomial(len(idx),count/len(idx),size=reps)
        onehot=np.eye(7,dtype=float)[codes].reshape(len(codes),-1)
        cubes.append((draws@onehot).astype(np.int64).reshape(reps,len(names),7))
    H=np.stack(cubes,axis=2)
    output={};details={}
    for j,name in enumerate(names):
        z=H[:,j]
        h=hist(grades[name],y)
        assert (z.sum(2)==np.array(list(map(sum,h)))).all()
        c=clopper(h)
        frac=z/z.sum(2,keepdims=True)
        inside=((frac>=c[:,:,0])&(frac<=c[:,:,1])).all(axis=(1,2))
        v=simulations(z)
        details[name]=v
        eligible=np.isfinite(v)
        types={'zero':v==0,'strict':v>0,'material':v>=.01,'outside':~eligible}
        w={}
        for k,mask in types.items():
            ex=np.flatnonzero(mask&inside)
            if len(ex) and k!='outside':
                index=int(ex[0])
                a=z[index].tolist()
                x=increment(*moments(a))
                assert x is not None and abs(float(x)-v[index])<1.e-10
                w[k]=dict(rep=index+1,counts=a,I_pp=float(x))
        output[name]=dict(reps=reps,intervals=c,inside=int(inside.sum()),
                          examples=w,frequencies={k:frequencies(t) for k,t in types.items()},
                          eligible_quantiles=np.quantile(v[eligible],[.025,.50,.975]) if np.any(eligible) else None)
    contrasts={}
    for left,right in [('targeted','matched'),('targeted','middle'),('selected','fixed'),
                       ('limited_targeted','limited_matched'),('limited_targeted','limited_middle'),
                       ('limited_selected_count','limited_fixed_count')]:
        if left not in details:continue
        d=details[left]-details[right]
        ok=np.isfinite(d)
        contrasts[left+'_'+right]=dict(eligible=int(ok.sum()),greater=frequencies(d>0),
                                       quantiles=np.quantile(d[ok],[.025,.50,.975]) if ok.any() else None)
    return output,contrasts,details
