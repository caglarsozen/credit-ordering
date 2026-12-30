"""Conservative simultaneous exclusion using five bounded population means."""
from pathlib import Path
from decimal import Decimal as D,localcontext
from fractions import Fraction as F
import csv,sys
from geometry import moments
from cohorts import save

def ub(n,r):
    with localcontext() as ctx:
        ctx.prec=55
        x=((D(100*r)).ln()/D(2*n)).sqrt()
        # Round outward with explicit rational slack. Check logarithm bound
        # by the lower Taylor sum of the positive exponential series.
        j=int(x*D(10**12))+1
    e=F(j,10**12)
    x=2*n*e*e
    u=v=F(1)
    for j in range(1,95):
        v*=x/j
        u+=v
    assert u>100*r
    return e

def bounds(h,r):
    m,p,n,q=moments(h)
    ep,eq=ub(sum(h[0]),r),ub(sum(h[1]),r)
    pl=p-ep;qu=q+eq
    lowP=m-6*p-5*ep
    lowQ=n-6*q-5*eq
    highQ=n-q+5*eq
    # On finite support, a positive observed sum of nonnegative outcomes
    # rules out population average zero, almost surely.
    observed_interior=(0<q and p<1 and m<3+3*p and n<3+3*q)
    A_lower=pl*lowQ/3-qu
    ell=lowP/(1-pl)
    cert=observed_interior and min(pl-qu,lowP,lowQ,A_lower,ell-highQ)>0
    row=dict(eP=ep,eQ=eq,lower_p=pl,upper_q=qu,lower_m_minus_6p=lowP,lower_n_minus_6q=lowQ,
             upper_u=highQ,lower_A=A_lower,lower_ell=ell,margin=ell-highQ)
    return dict(reserved=r,interior=observed_interior,zero=cert,values={k:float(x) for k,x in row.items()},
                fractions={k:str(x) for k,x in row.items()})
def run(folder,out):
    out=Path(out);out.mkdir(parents=True)
    with (Path(folder)/'all_results.csv').open(encoding='ascii') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==138
    full={};ncert=0
    for row in rows:
        if row['grade']=='batch':continue
        key='/'.join(row[s] for s in ('archive','period','grade'))
        h=[[int(row[z+str(i)]) for i in range(7)] for z in ('P','Q')]
        z=bounds(h,len(rows))
        full[key]=z
        if z['zero']:
            ncert+=1
            assert float(row['I_pp'])==0
        if key=='indonesia/all/targeted':
            one=bounds(h,1)
            print('Single grade',one['zero'],one['values'])
            print('Reserved',len(rows),z['zero'],z['values'])
    print('Fixed grade-period rows',len(full),'certificates',ncert)
    save(out/'independent.json',dict(single=one,simultaneous=full))
if __name__=='__main__':run(*sys.argv[1:3])
