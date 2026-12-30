"""Post-assessment checks. No altered labels, periods, cutoffs, or grading algorithms."""
from pathlib import Path
import csv,sys
from fractions import Fraction as F
import numpy as np
from scipy.stats import beta as beta_law
from geometry import moments,gates,domain,increment
from prices import report
from stability import iut,simulations,frequencies,block
from cohorts import load,save,TEST
from extended import price,exposure

def boxes(h,k):
    # Bonferroni exact marginal intervals, rounded outwards to 10^-9.
    a=.05/(28*k)
    def interval(z,n):
        lo=0 if z==0 else beta_law.ppf(a,z,n-z+1)
        hi=1 if z==n else beta_law.isf(a,z+1,n-z)
        return [F(int(np.floor(lo*10**9)),10**9),F(int(np.ceil(hi*10**9)),10**9)]
    return [[interval(z,sum(v)) for z in v] for v in h]
def extremum(bounds,c,maximize):
    z=[x[0] for x in bounds]
    remaining=1-sum(z)
    assert remaining>=0
    for j in sorted(range(len(z)),key=lambda j:c[j],reverse=maximize):
        a=min(remaining,bounds[j][1]-z[j])
        z[j]+=a;remaining-=a
    assert remaining==0
    return sum(v*w for v,w in zip(z,c))

def certificate(samples):
    per=[boxes(h,len(samples)) for h in samples]
    def span(group,coef):
        total=sum(sum(h[group]) for h in samples)
        return [sum(sum(h[group])*extremum(b[group],coef,maximum)
                    for b,h in zip(per,samples))/total for maximum in (False,True)]
    H=[0,0,0,0,1,1,1]
    p,q=[span(i,H) for i in (0,1)]
    low=[span(i,[k-6*H[k] for k in range(7)]) for i in (0,1)]
    cap=[span(i,[3+3*H[k]-k for k in range(7)]) for i in (0,1)]
    slack=[span(i,[3+H[k]-k for k in range(7)]) for i in (0,1)]
    U=span(1,[k-H[k] for k in range(7)])[1]
    margin=span(0,[k-6*H[k]-U*(1-H[k]) for k in range(7)])[0]
    amin=(p[0]*low[1][0]-q[1]*low[0][1])/3
    conditions=[q[0],p[0]-q[1],1-p[1],low[0][0],low[1][0],cap[0][0],cap[1][0],amin,margin]
    # Sharp lower linear-fractional bound on (m-6p)/(1-p), via sign bisection.
    left=F(-6);right=F(3)
    for _ in range(55):
        mid=(left+right)/2
        if span(0,[k-6*H[k]-mid*(1-H[k]) for k in range(7)])[0]>0:left=mid
        else:right=mid
    return dict(strata=len(samples),cell_bounds=[[[[float(x) for x in b] for b in a] for a in t] for t in per],
        lower_bounds=dict(zip(['q','p-q','1-p','m-6p','n-6q','3+3p-m','3+3q-n','A','negative_3G2'],map(float,conditions))),
        rational_lower_bounds=list(map(str,conditions)),full_slack_min=list(map(lambda x:float(x[0]),slack)),
        ell_lower=float(left),U_upper=float(U),certified_Clipped_C_zero=bool(min(conditions)>0))

def sampling(samples,rng,b=1999):
    return np.stack([rng.multinomial(sum(a),np.asarray(a)/sum(a),size=b) for a in samples],axis=1)
def evidence(draws):
    vals=simulations(draws)
    ok=np.isfinite(vals)
    return dict(finite=int(ok.sum()),strict=frequencies(vals>0),material=frequencies(vals>=.01),
                eligible_quantiles=np.quantile(vals[ok],[.025,.50,.975]) if ok.any() else None),vals
def run(source,out):
    source=Path(source);out=Path(out);out.mkdir(parents=True)
    A=load(source/'indonesia.json')['assessment']
    C=load(source/'cooperative.json')['assessment']
    b=1999
    rng=np.random.Generator(np.random.PCG64(2026123004))
    k='limited_fixed_count'
    scopes={'all':list(TEST),'jan_feb':list(TEST[:2]),'mar_apr':list(TEST[2:])}
    scopes.update({d:[d] for d in TEST})
    scopes.update({'without_'+d:[s for s in TEST if s!=d] for d in TEST})
    assert set(A)==set(scopes)
    h=[A[d]['targeted']['counts'] for d in TEST]
    certs={'iid_in_classes':certificate([A['all']['targeted']['counts']]),
           'iid_in_class_month':certificate(h)}
    for label,z in certs.items():
        print(label,z['certified_Clipped_C_zero'],z['ell_lower'],z['U_upper'],z['lower_bounds'],z['full_slack_min'])
    save(out/'certificates.json',certs)
    # Recheck every assessment split independently of its observed sign.
    alternative=load(source.parent/'extended'/'further.json')
    rows=[];peakerr=0
    for key,section in [('indonesia',A),('cooperative',C)]:
        for period in sorted(section):
            for code,est in sorted(section[period].items()):
                h=est['counts']
                a=moments(h)
                if domain(*a):
                    r=report(h,True)
                    assert r['probability']==est['probability']
                    err=r['check']['max_abs_error']
                    status=est['case']
                else:
                    assert key=='indonesia'
                    r=alternative[period][code]
                    status=r['region']
                    err=r['max_error']
                peakerr=max(peakerr,err)
                rows.append([key,period,code,est['case'],status,*map(sum,h),*h[0],*h[1],
                             *map(float,a),*est['gates'],*[r['pp'][j] for j in ('N','M','J','I','threshold')],err])
    cols=['archive','period','grade','registered_case','case_with_extension','P','Q']+[
            y+str(i) for y in ('P','Q') for i in range(7)]+['m','p','n','q','G1','G2','G3','G4',
            'N_pp','M_pp','J_pp','I_pp','upper_threshold_pp','max_LP_error']
    with (out/'all_results.csv').open('x',encoding='ascii',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(cols);writer.writerows(rows)
    print('LPs checked',len(rows),peakerr,flush=True)
    sims={d:sampling(A[d][k]['counts'],rng,b) for d in TEST}
    results={};values={}
    for key,period in scopes.items():
        obs=A[key][k]['counts']
        assert obs==np.sum([A[d][k]['counts'] for d in period],axis=0).tolist()
        draws=sum(sims[d] for d in period)
        v,values[key]=evidence(draws)
        results[key]=dict(draws=v,section=block(obs),iut=iut(obs),endpoint=report(obs,False))
        print(key,results[key]['endpoint']['pp']['I'],v['strict']['n'],v['material']['n'],
              results[key]['iut']['strict_max_p'],results[key]['iut']['material_max_p'])
    f0,f1,pooled=values['2020-03'],values['2020-04'],values['mar_apr']
    event=(f0==0)&(f1==0)&(pooled>0)
    fac={'both_zero_and_pooled_positive':frequencies(event),
         'both_zero_and_pooled_material':frequencies(event&(pooled>=.01))}
    coop={}
    for d in ('all','half1','half2'):
        obs=C[d]['selected']['counts']
        v,_=evidence(sampling(obs,rng,b))
        coop[d]=dict(draws=v,section=block(obs),iut=iut(obs))
    print('joint reversal',fac)
    save(out/'stability.json',dict(seed=2026123004,within_class_and_month=results,pattern=fac,cooperative=coop))
    with (out/'stratified.csv').open('x',encoding='ascii',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['replicate']+list(values))
        for i,row in enumerate(zip(*values.values()),1):
            writer.writerow([i]+[format(v,'.12g') if np.isfinite(v) else '' for v in row])
if __name__=='__main__':run(*sys.argv[1:3])
