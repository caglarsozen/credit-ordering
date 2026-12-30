"""One additional restricted-information experiment, labelled exploratory."""
from pathlib import Path
import sys,itertools,numpy as np
from cohorts import (FIT,VALID,IND,indonesia,decoding,decode,flags,save,sha,paired)
from fit import auc,screen,choose,optimise,fingerprint,summary
from geometry import increment,moments,hist

LEVELS=(.50,.60,.70,.75,.80,.85,.90,.95)

def orient(X,items):
    return np.column_stack([X[:,j['index']]*j['direction'] for j in items])

def rankmean(reference,x):
    res=[]
    for v,t in zip(reference.T,x.T):
        w=np.sort(v[np.isfinite(v)])
        z=(np.searchsorted(w,t,side='left')+np.searchsorted(w,t,side='right'))/(2*len(w))
        res.append(np.where(np.isfinite(t),z,.5))
    return np.column_stack(res).mean(axis=1)

def restricted_inputs(X,y):
    cols,_,_=screen(X,y)
    limited=np.full_like(X,np.nan)
    for i in cols:
        ok=np.isfinite(X[:,i])
        z=auc(X[ok,i],y[ok])
        if max(z,1-z)<=.75:
            limited[:,i]=X[:,i]
    _,_,items=screen(limited,y)
    assert len(items)==6
    return items

def tune_flags(train,v,y,dates):
    options=[]
    for t in train.T:
        q,idx=np.unique(np.nanquantile(t,LEVELS,method='linear'),return_index=True)
        options.append(list(zip(q,np.array(LEVELS)[idx])))
    def mask(a):return int.from_bytes(np.packbits(a,bitorder='little').tobytes(),'little')
    sets=[[(mask(x>=c),c,r) for c,r in row] for x,row in zip(v.T,options)]
    groups=[mask((dates==d)&(y==e)) for d in VALID for e in (1,0)]
    counts=np.array([u.bit_count() for u in groups]).reshape(3,2)
    single=[np.array([[(u[0]&g).bit_count() for g in groups] for u in row]) for row in sets]
    indices=np.array(list(itertools.product(*(range(len(z)) for z in sets))),dtype=int)
    sums=sum(u[j] for u,j in zip(single,indices.T))
    tail=np.zeros_like(sums)
    for i,vec in enumerate(itertools.product(*sets)):
        a=b=d=0
        for bit,_,_ in vec:
            carry=a&bit
            a^=bit
            d|=b&carry
            b^=carry
        tail[i]=[(g&d).bit_count() for g in groups]
    t=np.stack((sums,tail),axis=2).reshape(-1,3,2,2)
    pooled=t.sum(axis=1)
    sizes=counts.sum(0)
    stats=[pooled/sizes[None,:,None]]+[(pooled-t[:,i])/(sizes-counts[i])[None,:,None] for i in range(3)]
    values=[increment(*p.reshape(-1,4).T) for p in stats]
    i,z=choose(values,pooled[:,:,1].min(axis=1)>=30)
    if i is None:
        cuts=np.nanquantile(train,.8,axis=0).tolist()
        rates=[.80]*6
    else:
        cuts=[r[j][0] for j,r in zip(indices[i],options)]
        rates=[r[j][1] for j,r in zip(indices[i],options)]
    for j in (0,len(t)-1,i if i is not None else 0):
        c=[r[i0][0] for i0,r in zip(indices[j],options)]
        k=np.sum(v>=np.array(c),axis=1)
        for d,skip in enumerate((None,)+VALID):
            ok=dates!=skip if d else np.ones(len(y),bool)
            a=np.array(list(map(float,moments(hist(k[ok],y[ok])))))
            assert np.max(abs(a-stats[d][j].ravel()))<1.e-12
    z.update(cuts=cuts,quantiles=rates,unique_options=list(map(len,options)))
    return z

def build(raw):
    X,r,dates=indonesia(raw,FIT+VALID)
    tr=np.isin(dates,FIT)
    mapping=decoding(r[tr])
    y=decode(r,mapping)
    items=restricted_inputs(X[tr],y[tr])
    A=orient(X,items)
    train,v=A[tr],A[~tr]
    vy,vd=y[~tr],dates[~tr]
    h=tune_flags(train,v,vy,vd)
    score=rankmean(train,v)
    rules,z=optimise(score,vy,vd)
    grades=paired(score,rules)
    grades['fixed_count']=flags(X[~tr],items).sum(axis=1)
    grades['selected_count']=(v>=np.array(h['cuts'])).sum(axis=1)
    results={k:summary(g,vy) for k,g in grades.items()}
    for s,name in ((h,'selected_count'),(z,'targeted')):
        if not s['fallback']:
            assert abs(results[name]['I_pp']-s['components'][0])<1.e-10
    return dict(label='exploratory',mapping=mapping,fields=items,rules=rules,
                train_missing=np.isnan(train).sum(0),validation_missing=np.isnan(v).sum(0),
                validation_score_hash=fingerprint(score),auc_validation=auc(score,vy),
                count_search=h,grade_search=z,validation=results),train,A
def run(raw,out):
    folder=Path(out)
    folder.mkdir(parents=True)
    z,_,_=build(raw)
    save(folder/'restricted.json',z)
    print('fields',[x['name'] for x in z['fields']],z['auc_validation'])
    print(z['count_search'],z['grade_search'])
    print(z['rules']['targeted'])
    print('SHA256',sha(folder/'restricted.json'))
if __name__=='__main__':run(*sys.argv[1:3])
