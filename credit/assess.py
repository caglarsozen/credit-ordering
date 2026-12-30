"""Assess the two frozen rules. No grid search or refitting on the evaluation cohorts."""
from pathlib import Path
import csv,sys,numpy as np
from cohorts import (load,save,sha,serial,TEST,indonesia,cooperative,totals,decode,flags,grade,paired,
                     indicators,overlap,cutoffs)
from fit import develop,predict,auc,fingerprint
from restricted import build,orient,rankmean
from prices import report
from geometry import hist,domain,moments
from stability import resample,block,iut

def checksame(x,y,top):
    result=[]
    for e in (1,0):
        a=x[y==e];b=top[y==e]
        movements=np.zeros((7,7),dtype=np.int64)
        np.add.at(movements,(a,b),1)
        shifts=[int((b>=k).sum()-(a>=k).sum()) for k in range(1,7)]
        assert shifts[3:]==[0]*3
        assert all(np.array_equal(b>=k,a>=k) for k in (4,5,6))
        assert int((b-a).sum())==sum(shifts)
        result.append(dict(changed=int((b!=a).sum()),new_minus_old=shifts,transition=movements))
    return result

def test_id(raw,z,clf,Xold,restr,train,old):
    X,r,mo=indonesia(raw,TEST)
    yy=decode(r,z['mapping'])
    assert len(yy)==37575 and z['mapping']==restr['mapping']
    s=predict(clf,X,z['columns'])
    g=paired(s,z['rules'])
    g['direct']=flags(X,z['flags']).sum(axis=1)
    batch=np.zeros(len(yy),int)
    for d in TEST:
        at=mo==d
        batch[at]=grade(s[at],cutoffs(s[at],z['rules']['targeted']['rates']))
    g['batch']=batch
    xx=orient(X,restr['fields'])
    rs=rankmean(train,xx)
    g.update({'limited_'+k:v for k,v in paired(rs,restr['rules']).items()})
    g['limited_fixed_count']=flags(X,restr['fields']).sum(1)
    g['limited_selected_count']=(xx>=np.array(restr['count_search']['cuts'])).sum(1)
    assert all(0<=min(g1)<=max(g1)<=6 for g1 in g.values())
    split={'all':np.ones(len(yy),bool),**{d:mo==d for d in TEST},
           'jan_feb':np.isin(mo,TEST[:2]),'mar_apr':np.isin(mo,TEST[2:]),
           **{'without_'+d:mo!=d for d in TEST}}
    audit=dict(counts=totals(raw,z['mapping']),raw_order_auc=auc(s,yy),
        restricted_order_auc=auc(rs,yy),logit_sha=fingerprint(s),restricted_rank_sha=fingerprint(rs),
        repeats=overlap(Xold,X[:,z['columns']]),restricted_repeats=overlap(old,xx),
        feature_missing=np.isnan(X[:,z['columns']]).sum(0),flag_missing=np.isnan(orient(X,z['flags'])).sum(0),
        limited_missing=np.isnan(xx).sum(0),
        matched={p+k:checksame(g[p+k],yy,g[p+'targeted']) for p in ('','limited_') for k in ('matched','middle')})
    return yy,g,split,audit

def test_coop(raw,z,Xold):
    X,r=cooperative(raw,True)
    y=decode(r,z['mapping'])
    g={k:indicators(X,v).sum(axis=1) for k,v in z['rules'].items()}
    perm=np.random.Generator(np.random.PCG64(2026123002)).permutation(len(y))
    first=np.zeros(len(y),bool)
    first[np.array_split(perm,2)[0]]=True
    split={'all':np.ones(len(y),bool),'half1':first,'half2':~first}
    audit=dict(repeats=overlap(Xold,X),missing=np.isnan(X).sum(0),
               SKOK_nonnegative=int((X[:,3]>=0).sum()),SKOK_positive=int((X[:,3]>0).sum()),
               BIK_nonnegative=int((X[:,2]>=0).sum()))
    return y,g,split,audit

def evaluate(name,folder,rng,yy,g,split,audit):
    summary={}
    for d,w in split.items():
        summary[d]={}
        for k,v in g.items():
            c=hist(v[w],yy[w])
            r=report(c,d=='all')
            r['grade_auc']=auc(v[w],yy[w])
            if d=='all':
                if domain(*moments(c)):
                    r['section']=block(c)
                    r['iut']=iut(c)
                print(name,k,'class sizes',list(map(sum,c)),r['case'],r['pp'],flush=True)
            summary[d][k]=r
    for k in g:
        result=summary['all'][k]['counts']
        for keys in ((list(TEST),['jan_feb','mar_apr']) if name=='indonesia' else (['half1','half2'],)):
            assert np.array_equal(sum(np.array(summary[d][k]['counts']) for d in keys),np.array(result))
    save(folder/(name+'.json'),dict(assessment=summary,audit=audit,seed=2026123003))
    out,pairs,series=resample(g,yy,rng)
    save(folder/(name+'_resampling.json'),dict(rules=out,contrasts=pairs))
    with (folder/(name+'_paired.csv')).open('x',encoding='ascii',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['replicate']+list(series))
        for i,row in enumerate(zip(*series.values()),1):
            writer.writerow([i]+['' if not np.isfinite(r) else format(r,'.12g') for r in row])

def run(raw,base,aux,out):
    folder=Path(out)
    folder.mkdir(parents=True)
    frozen=load(base)
    small=load(aux)
    # A reproducibility check on training and calibration only, byte-for-byte.
    z,clf,Xa,Xb=develop(raw)
    h,train,old=build(raw)
    assert serial(z)==serial(frozen) and serial(h)==serial(small),'Rule lock mismatch'
    print('rules verified before evaluation',sha(base),sha(aux),flush=True)
    rng=np.random.Generator(np.random.PCG64(2026123003))
    evaluate('indonesia',folder,rng,*test_id(raw,frozen['indonesia'],clf,Xa,small,train,old))
    evaluate('cooperative',folder,rng,*test_coop(raw,frozen['cooperative'],Xb))
    for p in sorted(folder.iterdir()):
        print(p.name,sha(p))
if __name__=='__main__':
    run(*sys.argv[1:5])
