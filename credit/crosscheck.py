"""Compare exact lower bounds, R feasible budgets and one-step regrading witnesses."""
from pathlib import Path
from fractions import Fraction as F
import csv,sys
from cohorts import load,save
from prices import report

def run(path,feasible,out):
    out=Path(out);out.mkdir(parents=True)
    obj=load(path)
    with Path(feasible).open(encoding='ascii') as src:rows=list(csv.DictReader(src))
    results={}
    for key,z in obj.items():
        a,t,b=key.split('/')
        states=[r for r in rows if (r['dataset'],r['group'],r['rule'])==(a,t,b)]
        k0=min(int(k['budget']) for k in states if int(k['zero']))
        km=min(int(k['budget']) for k in states if int(k['below']))
        assert z['zero']['budget']==k0 and z['below_tolerance']['budget']==km
        assert len(states)==len(z['trace'])==k0+1
        for row,w in zip(states,z['trace']):
            assert int(row['budget'])==w['budget'] and w['outside']==0
            if a=='indonesia':
                assert int(row['feasible'])==w['total'] and int(row['zero'])==w['by_value'][0]
                assert int(row['below'])==sum(w['by_value'][:2])
        plan=[]
        for j in sorted(set([km-1,km,k0-1,k0])):
            h=[v.copy() for v in z['original']['counts']]
            assert h[0][3]>=j
            h[0][3]-=j;h[0][4]+=j
            w=report(h,True)
            r=states[j]
            I=F(w['probability']['I'])*100
            assert abs(float(I)-float(r['P_three_to_four_pp']))<1e-10
            if a=='indonesia':
                assert (I<F(1,100))==(j>=km) and (I==0)==(j>=k0)
                assert abs(float(I)-float(r['minimum_pp']))<1.e-10
            plan.append(dict(edits=j,pp=float(I),exact_pp=str(I),case=w['case'],gates=w['gates'],
                 discrepancy=w['check']['max_abs_error']))
        results[key]=dict(radius_zero=k0,radius_tolerance=km,
            permitted_moment_tuples=sum(int(k['feasible']) for k in states),three_to_four=plan)
        print(key,results[key]['permitted_moment_tuples'],[(r['edits'],r['pp']) for r in plan])
    save(out/'verified.json',results)
if __name__=='__main__':run(*sys.argv[1:4])
