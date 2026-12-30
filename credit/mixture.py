"""Exact two-source pooling certificates. No change to credit grades or months."""
from fractions import Fraction as F
from math import comb
import csv,sys
from pathlib import Path
from cohorts import load,save
from geometry import gates,increment,moments,domain
from prices import exact

class Polynomial:
    def __init__(self,c):
        z=list(c) if isinstance(c,(tuple,list)) else [c]
        while len(z)>1 and z[-1]==0:z.pop()
        self.c=tuple(map(F,z))
    def __add__(self,o):
        if not isinstance(o,Polynomial):o=Polynomial(o)
        a,b=self.c,o.c
        return Polynomial([(a[i] if i<len(a) else 0)+(b[i] if i<len(b) else 0)
                           for i in range(max(len(a),len(b)))])
    __radd__=__add__
    def __neg__(self):return Polynomial([-i for i in self.c])
    def __sub__(self,o):return self+(-o)
    def __rsub__(self,o):return (-self)+o
    def __mul__(self,o):
        if not isinstance(o,Polynomial):o=Polynomial(o)
        z=[F(0)]*(len(self.c)+len(o.c)-1)
        for i,a in enumerate(self.c):
            for j,b in enumerate(o.c):z[i+j]+=a*b
        return Polynomial(z)
    __rmul__=__mul__
    def __truediv__(self,o):return self*F(1,o)
    def __call__(self,u):
        z=F(0)
        for c in reversed(self.c):z=z*u+c
        return z
    def bernstein(self):
        d=len(self.c)-1
        return [sum(self.c[j]*F(comb(i,j),comb(d,j)) for j in range(i+1)) for i in range(d+1)]

def changes(coefs):
    s=[a>0 for a in coefs if a]
    return sum(x!=y for x,y in zip(s,s[1:]))

def isolate(P):
    # Bernstein variation on [0,1] via Descartes after t=z/(1+z).
    ans=[]
    def recurse(v,lo,hi,depth=0):
        assert depth<100
        c=changes(v)
        if c==0:return
        if c==1 and v[0]*v[-1]<0:
            left=P(lo)
            for _ in range(55):
                m=(lo+hi)/2
                u=P(m)
                if u==0:
                    lo=hi=m
                    break
                if u*left>0:lo=m
                else:hi=m
            assert P(lo)*P(hi)<=0
            ans.append((lo,hi))
            return
        m=(lo+hi)/2
        a=[v[0]];b=[v[-1]]
        while len(v)>1:
            v=[(x+y)/2 for x,y in zip(v,v[1:])]
            a.append(v[0]);b.append(v[-1])
        if v[0]==0:ans.append((m,m))
        recurse(a,lo,m,depth+1)
        recurse(b[::-1],m,hi,depth+1)
    recurse(P.bernstein(),F(0),F(1))
    assert P(F(0)) and P(F(1))
    return sorted(ans)

def strip(z):
    m,p,n,q=z
    return ((m-6*p)/(1-p),(n-4*q)/(1-q),n-q)
def vec(a):return [str(x) for x in a]

def rectangle(A,B):
    def point(u,v):
        m,p,n,q=A;M,P,N,Q=B
        z=(m+u*(M-m),p+u*(P-p),n+v*(N-n),q+v*(Q-q))
        assert domain(*z)
        return gates(*z)[0]
    z=[F(0),F(1,2),F(1)]
    def coef(v):return [v[0],2*v[1]-(v[0]+v[2])/2,v[2]]
    def transpose(X):return list(map(list,zip(*X)))
    cert=[]
    for k in (2,3):
        v=[[point(x,y)[k] for y in z] for x in z]
        t=transpose([coef(row) for row in transpose([coef(row) for row in v])])
        assert min(map(min,t))>0
        for u,v in ((F(1,4),F(3,5)),(F(3,7),F(1,3))):
            basis=lambda x:[(1-x)**2,2*x*(1-x),x**2]
            assert point(u,v)[k]==sum(ca*cb*t[i][j] for i,ca in enumerate(basis(u))
                                                     for j,cb in enumerate(basis(v)))
        cert.append(dict(minimum=float(min(map(min,t))),exact=[vec(r) for r in t]))
    l,h,U=strip(A)
    L,H,t=strip(B)
    assert l<h<U and H<t<L and l<L and h>H and U>t
    return cert

def construct(A,B,base1,base2):
    t=Polynomial([0,1])
    u=(1-t)*base1;v=t*base2
    dP=u+v
    a=(1-t)*(1-base1);c=t*(1-base2)
    dQ=a+c
    m,p=[(u*A[i]+v*B[i])*dQ for i in (0,1)]
    n,q=[(a*A[i]+c*B[i])*dP for i in (2,3)]
    C=dP*dQ
    b=F(2,3)
    x=(m-6*p)/3;y=(n-6*q)/3
    w=C-p-x;W=C-q-y
    S=w+W;D=x+y+b*(p+q)
    H=p*y-q*x;T=x*W-y*w
    g1=T-b*q*(C-p);g2=q*w-g1
    g3=H*S-T*D;g4=x*D-H
    Z=H*(S-b*q)+D*g2
    E=(1+b)*S+b*(x+y)
    R=p*(x+y)*(y+b*q)
    priceU=b*q*H*g1*g4-C*Z*R/10000
    priceV=b*g2*g3-C*Z*E/10000
    raw=[m,p,n,q]
    def eval_at(s):return tuple(z(s)/C(s) for z in raw)
    polys={'lower':g1,'upper':g2,'U':priceU,'V':priceV}
    for s in (F(0),F(1,2),F(1),F(3,7),F(11,20)):
        mo=eval_at(s)
        assert domain(*mo)
        assert [k(s)/C(s)**d for k,d in zip((g1,g2,g3,g4),(2,2,3,2))]==list(gates(*mo)[0])
        assert (increment(*mo)>=F(1,100))==(min(g1(s),g2(s))>0 and min(priceU(s),priceV(s))>=0)
    return polys,eval_at

def scheme(A,B,r,s,actual):
    polys,z=construct(A,B,r,s)
    cert={}
    roots=[]
    for k,p in polys.items():
        brackets=isolate(p)
        cert[k]=dict(power=vec(p.c),bernstein=vec(p.bernstein()),
                     brackets=[vec(pair) for pair in brackets],values=[float((lo+hi)/2) for lo,hi in brackets])
        roots.extend((lo,hi,k) for lo,hi in brackets)
    roots=sorted(roots)
    for (_,y,_),(x,_,_) in zip(roots,roots[1:]):assert y<x
    segments=[]
    for a,b in zip([(F(0),F(0),'left')]+roots,roots+[(F(1),F(1),'right')]):
        t=(a[1]+b[0])/2
        v=increment(*z(t))
        assert v is not None
        segments.append(dict(from_root=a[2],to_root=b[2],left=float(a[1]),right=float(b[0]),
            sample=str(t),I_pp=float(v),strict=v>0,material=v>=F(1,100)))
    valid=[u for u in segments if u['strict']]
    high=[u for u in segments if u['material']]
    assert valid and high and all(left['to_root']==right['from_root'] for left,right in zip(high,high[1:]))
    assert valid[0]['from_root']=='lower' and valid[-1]['to_root']=='upper'
    assert all(a['right']<=b['left'] for a,b in zip(segments,segments[1:]))
    h=z(actual)
    return dict(roots=cert,segments=segments,strict_open=[valid[0]['left'],valid[-1]['right']],
            material_closed=[high[0]['left'],high[-1]['right']],observed_fraction=str(actual),
            actual_moments=vec(h),actual_pp=float(increment(*h))),z

def run(src,folder):
    out=Path(folder);out.mkdir(parents=True)
    D=load(src)['assessment']
    code='limited_fixed_count'
    rows={k:D[k][code]['counts'] for k in D}
    m,a=[rows[k] for k in ('2020-03','2020-04')]
    A=moments(m);B=moments(a)
    cert=rectangle(A,B)
    print('Bernstein lower bounds',[t['minimum'] for t in cert])
    P=[sum(x[0]) for x in (m,a)]
    Q=[sum(x[1]) for x in (m,a)]
    N=[i+j for i,j in zip(P,Q)]
    observed=F(N[1],sum(N))
    raw,path=scheme(A,B,F(P[0],N[0]),F(P[1],N[1]),observed)
    equal,equalpath=scheme(A,B,F(1,2),F(1,2),F(1,2))
    assert path(observed)==moments(rows['mar_apr'])
    for result in [raw,equal]:
        print(result['strict_open'],result['material_closed'],result['actual_pp'])
        print('roots',{k:r['values'] for k,r in result['roots'].items()})
    ratio=[str(F(x[1],sum(x))) for x in (P,Q)]
    data=dict(march=vec(A),april=vec(B),conditional_april=ratio,bernstein=cert,
              record_mix=raw,balanced=equal,strip={k:vec(strip(moments(v))) for k,v in rows.items()})
    save(out/'certified.json',data)
    # Uniform grid for graphics only. It is never used to estimate the endpoints.
    with (out/'path.csv').open('x',encoding='utf8',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['april_share','ell_P','h_Q','U_Q','N_pp','M_pp','J_pp','I_pp','equal_weights_I_pp','observed'])
        for t in sorted({F(i,400) for i in range(401)}|{observed}):
            z=path(t)
            prices=exact(z)[1]
            pp=[float(prices[x]*100) for x in ('N','M','J','I')]
            assert abs(pp[-1]-float(increment(*z)))<1.e-12
            writer.writerow([float(t),*map(float,strip(z)),*pp,float(increment(*equalpath(t))),int(t==observed)])

if __name__=='__main__':run(*sys.argv[1:3])
