"""Supplementary domains: conditional reconstruction B and clipped endpoint segments in C.
The pre-specified eligibility flags are left as recorded. Results here are separate.
"""
import sys,numpy as np
from pathlib import Path
from fractions import Fraction as F
from itertools import combinations
from cohorts import load,save
from geometry import gates,moments,domain
from prices import vertices,finite,coupled,value,loss,switches,likelihood,report,B,exact

def intervals(m,r):
    return [(F(1),F(1))]+[(r+max(0,(m-6*r-(j-1)*(1-r))/(4-j)),r+min(1-r,(m-4*r)/j))
                           for j in (1,2,3)]+[(r,r)]+[
        (max(0,(m-3*(1-r)-(j-1)*r)/(7-j)),min(r,(m-4*r)/(j-4))) for j in (5,6)]+[(0,0)]
def exposure(h):
    m,p,n,q=h
    if not 0<q<p<1:return 'unclassified',None,None
    lam=(p*n-q*m)/(p-q)
    nu=((1-q)*m-(1-p)*n)/(p-q)
    if 0<=lam<=3 and 4<=nu<=6:return 'kernel',lam,nu
    if (6*p<m<3+3*p and 6*q<n<3+3*q and lam>0 and nu>6):
        return ('full_C' if (m<3+p and n<3+q) else 'clipped_C'),lam,nu
    return 'unclassified',lam,nu
def envelope(lines,l,r):
    nodes={l,r}
    for (u,v),(a,b) in combinations(lines,2):
        if v!=b:
            t=(a-u)/(v-b)
            if l<t<r:nodes.add(t)
    return max((min(i+j*t for i,j in lines)/(1+t),t) for t in nodes),nodes

def path_check(d,ts,ref,prices):
    # Verification on every open interval and both endpoints by affine evaluation.
    x,y,w,W,p,q,l,r,h,U,V,e,f,first,km,kp,tau=d
    def extremes(x,w,p,j):
        return ((x,w,p,0),(x+B*j,w-B*j,p-j,j))
    P=extremes(x,w,p,U)
    Q=extremes(y,W,q,V)
    def dot(x,z):return sum(a*b for a,b in zip(x,z))
    def gap(z,u):
        return value(ref,u)-(1-u)*min(dot(a,z) for a in P)+u*max(dot(a,z) for a in Q)
    one=(1,)*4
    zero=(0,)*4
    cap=B/(1+B)
    def action(t,kind):
        if t<l:return one
        if t>=h:return zero
        if kind=='N':
            v=B*km/(km+kp);b=B-v
        elif kind=='M':v=F(0);b=cap
        else:b=v=tau
        if t<r:
            scores=[a+c*t for a,c in e]
            i=max(j for j,u in enumerate(scores) if u==min(scores))
            if kind=='N':
                return ((1,b/B,1,1-B+b),(1,0,1,1-B+b),(1-b/B,0,1,1-B+b))[i]
            if t<first:
                assert i!=2
                return one if i==0 else (1,0,1,1)
            return ((1-b,1-b/cap,1,1-b),(1-b,0,1,1-b),(b/B,0,1,1-b))[i]
        scores=[a+c*t for a,c in f]
        i=max(j for j,u in enumerate(scores) if u==min(scores))
        return ((v/B,0,1,1-v),(0,0,1,1-v),(0,0,1-v,1-v))[i]
    info={}
    for kind in ('N','M','J'):
        previous=one
        peak=F(0)
        for a,b in zip(ts,ts[1:]):
            mid=(a+b)/(2-a-b)
            z=action(mid,kind)
            assert 0<=min(z)<=max(z)<=1
            if kind!='N':assert z[1]<=z[0]<=z[3]<=z[2]
            if kind!='M':assert all(s<=t for s,t in zip(z,previous))
            previous=z
            peak=max(peak,gap(z,a),gap(z,b))
        assert peak==prices[kind],(kind,peak,prices)
        info[kind]=str(peak)
    return info

def price(h,check=True):
    m,p,n,q=h
    region,lam,nu=exposure(h)
    out=dict(region=region,lambda0=str(lam),nu=str(nu))
    if region=='unclassified':return out
    ref=[(F(0),F(0)),(F(1),F(1)),(p,q)]
    T=[(F(a),F(b)) for (a,_),(_,b) in zip(intervals(m,p),intervals(n,q))]
    if region=='kernel':
        N=M=J=F(0)
        knots=switches(ref)|switches(T)
    else:
        g,(_,x,y,w,W,S,D,A,C)=gates(*h)
        ref.append((p+x,q+y))
        l,r,h0=w/W,x/y,p/q
        assert 0<l<r<h0
        U,V=min(p,w/B),min(q,W/B)
        e=[(-w/B,W/B),(0,V),(x/B,-y/B)]
        f=[(-x/B,y/B),(U,F(0)),(p,-q)]
        (km,s),early=envelope(e,l,r)
        (kp,t),late=envelope(f,r,h0)
        assert kp==min(A/D,U*y/(x+y+B*U))
        first=max(x/(y+(1+B)*V),((1+B)*w+B*x)/((1+B)*W+B*y))
        nodes=[first,s]
        if W>B*q and first<w/(W-B*q)<s:nodes.append(w/(W-B*q))
        assert l<first<s<r<t<h0
        lines=[]
        for z in nodes:
            v=min(i+j*z for i,j in e)
            lines.append((B*v/(1+z),max(0,(1+B)*v-x+y*z)/(1+z)))
        N=B*kp*km/(kp+km)
        M=lines[0][0]
        J=max(a*kp/(kp+b) for a,b in lines)
        assert J>=max(M,N)
        tau=max([F(0)]+[(a-J)/b for a,b in lines if b>0])
        assert tau<=B/(1+B) and tau*kp<=J
        ordered=[(F(0),F(0)),(F(1),F(1)),(p,q),(x+p,y+q+B*V),(p+x/(1+B),q+y/(1+B))]
        assert M==loss(ref,ordered)
        R=(x*(W-B*q)-y*w)/(q*w)
        assert (J>max(M,N))==(W>B*q and B<R<1+B and C/S<kp<x)
        assert (J>max(M,N))==(min(g[:2])>0 and C/S<kp<x)
        knots=switches(ref)|switches(ordered)|switches(T)|set(map(likelihood,early|late|set(nodes)))
        out.update(U_P=str(U),U_Q=str(V),kplus=str(kp),kplus_uncapped=str(A/D),
                   R=str(R),L=str(C/S),late_peak_capped=kp<A/D,slack=[str(3+p-m),str(3+q-n)])
        d=(x,y,w,W,p,q,l,r,h0,U,V,e,f,first,km,kp,tau)
    prices=dict(N=N,M=M,J=J,I=J-max(N,M),JminusN=J-N,JminusM=J-M,threshold=loss(ref,T))
    assert prices['threshold']>=J
    if domain(*h):assert exact(h)[1]==prices
    out['probability']={k:str(v) for k,v in prices.items()}
    out['pp']={k:float(100*v) for k,v in prices.items()}
    if region!='kernel':out['exact_path']=path_check(d,sorted(knots),ref,prices)
    if check:
        X,Y=vertices(m,p),vertices(n,q)
        for i,(a,b) in enumerate(T):
            assert max(abs(X[:,i:].sum(1).min()-float(a)),abs(Y[:,i:].sum(1).max()-float(b)))<1.e-9
        u=sorted(knots)
        l=list(map(float,u))
        vals=[finite(h,z) for z in l]
        numeric=dict(N=coupled(X,Y,l,vals,False),J=coupled(X,Y,l,vals,True),
                     M=max(coupled(X,Y,[z],[v],True) for z,v in zip(l,vals)))
        err=max(max(abs(a-float(value(ref,b))) for a,b in zip(vals,u)),
                max(abs(v-float(prices[k])) for k,v in numeric.items()))
        assert err<1.e-8
        out.update(max_error=err,lp=numeric,knots=list(map(str,u)))
    return out

def run(assessment,out):
    out=Path(out);out.mkdir(parents=True)
    data=load(Path(assessment)/'indonesia.json')['assessment']
    synthetic={}
    for name,j in [('old',(180,15,120,5)),('short_P',(534,83,60,5)),('short_both',(534,80,459,65))]:
        vals=tuple(F(x,100) for x in j)
        synthetic[name]=dict(moments=list(map(str,vals)),result=price(vals))
        print('synthetic',name,synthetic[name]['result'].get('region'),synthetic[name]['result'].get('pp'))
    save(out/'synthetic.json',synthetic)
    answer={}
    for k,z in data.items():
        answer[k]={}
        for key,r in z.items():
            if r['case']!='outside':continue
            a=moments(r['counts'])
            ans=price(a,check=True)
            answer[k][key]=ans
            if k=='all' or key=='targeted':
                print(k,key,ans['region'],ans.get('pp'),flush=True)
    save(out/'further.json',answer)
if __name__=='__main__':run(*sys.argv[1:3])
