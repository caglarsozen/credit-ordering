"""Post-assessment robustness in grade replacements. No access to raw records."""
from fractions import Fraction as F
import csv,sys
from pathlib import Path
from geometry import increment,moments
from prices import report
from cohorts import save
def layers(maximum):
    moves=sorted(set((j-i,int(j>=4)-int(i>=4)) for i in range(7) for j in range(7) if i!=j))
    ans=[{(0,0):()}]
    seen={(0,0)}
    for budget in range(1,maximum+1):
        layer={}
        for (u,v),path in ans[-1].items():
            for a,b in moves:
                key=u+a,v+b
                if key in seen:continue
                layer[key]=path+((a,b),)
                seen.add(key)
        ans.append(layer)
    return ans
def integer_result(P,Q,r,t,s,u):
    # r,s are the grade totals, t,u are upper-band counts.
    # C times each moment gives integer x,y,w,W,p,q, with p,q divisible by 3.
    C=3*P*Q
    m,p,n,q=3*r*Q,3*t*Q,3*s*P,3*u*P
    if not (0<q<p<C and 6*p<m<3*C and 6*q<n<3*C and m>=n):return None
    x,y=(m-6*p)//3,(n-6*q)//3
    w,W=C-p-x,C-q-y
    S=w+W;D=x+y+2*((p+q)//3)
    A=p*y-q*x;B=x*W-y*w
    G1=B-2*(q//3)*(C-p);G2=q*w-G1;G3=A*S-B*D;G4=x*D-A
    if min(G1,G2,G3,G4)<=0:return 0
    Z=A*(S-2*(q//3))+D*G2
    tripleE=5*S+2*(x+y)
    R=p*(x+y)*(y+2*(q//3))
    assert min(Z,tripleE,R)>0
    return 2 if 20000*(q//3)*A*G1*G4>=C*Z*R and 20000*G2*G3>=C*Z*tripleE else 1

def check_state(P,Q,r,t,s,u):
    h=F(r,P),F(t,P),F(s,Q),F(u,Q)
    z=increment(*h)
    y=integer_result(P,Q,r,t,s,u)
    assert (None if z is None else 0 if z==0 else 1 if z<F(1,100) else 2)==y
def realise(hist,changes):
    # Construct an explicit path using only original source cells.
    src=list(hist);dest=list(hist);selected=[]
    for a,b in changes:
        options=[i for i in range(7) if src[i] and 0<=i+a<7 and int(i+a>=4)-int(i>=4)==b]
        if not options:return None
        i=max(options,key=lambda i:src[i])
        src[i]-=1;dest[i]-=1;dest[i+a]+=1
        selected.append((i,i+a))
    return dict(counts=dest,edits=selected)
def total(row):
    return sum(k*v for k,v in enumerate(row)),sum(row[4:])
def find(h,all_layers):
    P,Q=map(sum,h)
    (r,t),(s,u)=map(total,h)
    assert integer_result(P,Q,r,t,s,u)==2
    trace=[];answers={}
    for budget in range(len(all_layers)):
        num=[0,0,0]
        outside=0
        witnesses={}
        for i in range(budget+1):
            for (a,b),c in sorted(all_layers[i].items()):
                for (d,e),f in sorted(all_layers[budget-i].items()):
                    args=(P,Q,r+a,t+b,s+d,u+e)
                    k=integer_result(*args)
                    if k is None:
                        outside+=1
                        continue
                    num[k]+=1
                    if num[k]<=2 or (sum(num)%157==0):check_state(*args)
                    for threshold in (1,2):
                        if k>=threshold or threshold in answers or threshold in witnesses:continue
                        left=realise(h[0],c);right=realise(h[1],f)
                        if left is None or right is None:continue
                        counts=[left['counts'],right['counts']]
                        assert tuple(map(total,counts))==((r+a,t+b),(s+d,u+e))
                        rep=report(counts,True)
                        assert rep['pp']['I']==0 if k==0 else 0<rep['pp']['I']<.01
                        assert rep['check']['max_abs_error']<1.e-8
                        witnesses[threshold]=dict(P_edits=left['edits'],Q_edits=right['edits'],
                            budget=budget,certificate=rep)
        trace.append(dict(budget=budget,by_value=num,outside=outside,total=sum(num)+outside))
        if outside:break
        for j in (1,2):
            if sum(num[:j])>0 and j not in answers:
                answers[j]=witnesses.get(j,dict(budget=None))
        if len(answers)==2:break
    return dict(original=report(h),trace=trace,zero=answers.get(1),below_tolerance=answers.get(2))
def main(path,target):
    p=Path(target);p.mkdir(parents=True)
    with Path(path).open(encoding='ascii') as f:rows=list(csv.DictReader(f))
    assert len(rows)==138
    graph=layers(12)
    data={}
    for row in rows:
        if not float(row['I_pp'])>0:continue
        key='/'.join(row[k] for k in ('archive','period','grade'))
        h=[[int(row[z+str(i)]) for i in range(7)] for z in 'PQ']
        result=find(h,graph)
        print(key,sum(x['total'] for x in result['trace']),'totals',flush=True)
        for endpoint in ('zero','below_tolerance'):
            w=result[endpoint]
            if w and w.get('budget') is not None:
                print(endpoint,w['budget'],w['P_edits'],w['Q_edits'],w['certificate']['pp']['I'],flush=True)
            else:print(endpoint,'inconclusive',flush=True)
        data[key]=result
    assert len(data)==3
    save(p/'edits.json',data)
if __name__=='__main__':main(*sys.argv[1:3])
