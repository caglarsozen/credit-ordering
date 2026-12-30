"""Train one score and lock its grades, with no access to evaluation outcomes."""
from pathlib import Path
import sys,hashlib,numpy as np
from itertools import product
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from cohorts import (FIT,VALID,IND,COOP,NORMAL,COOP_LEVELS,FIXED,cutoffs,decode,decoding,
                     save,sha,paired,flags,indicators,indonesia,cooperative,serial)
from geometry import increment,hist,moments
from synthetic import grid

def auc(x,y):
    n1=np.sum(y)
    n0=len(y)-n1
    assert min(n1,n0)>0
    return (rankdata(x)[y==1].sum()-n1*(n1+1)/2)/(n0*n1)

def screen(X,y):
    screened=[]
    log={}
    for i in range(X.shape[1]):
        x=X[:,i]
        ok=np.isfinite(x)
        if ok.mean()<.8:
            log[IND[i]]='support'
            continue
        c=np.unique(x[ok],return_counts=True)[1]
        if c.max()>.99*ok.sum():
            log[IND[i]]='concentration'
            continue
        a=auc(x[ok],y[ok])
        if max(a,1-a)>.95:
            log[IND[i]]='univariate'
            continue
        screened.append((i,a))
    ranking=sorted(screened,key=lambda z:(-abs(z[1]-.5),z[0]))
    cols=[t[0] for t in screened]
    assert len(ranking)>=6
    def norm(k):
        x=X[:,k]
        r=rankdata(np.where(np.isfinite(x),x,np.nanmedian(x)))
        return (r-r.mean())/np.linalg.norm(r-r.mean())
    kept=[]
    dirs=dict(screened)
    vectors=[]
    for i,_ in ranking:
        t=norm(i)
        if all(abs(np.dot(t,j))<.75 for j in vectors):
            kept.append(i)
            vectors.append(t)
        if len(kept)==6:break
    if len(kept)<6:
        kept.extend([i for i,_ in ranking if i not in kept][:6-len(kept)])
    direct=[]
    for i in kept:
        sign=1 if dirs[i]>=.5 else -1
        direct.append(dict(index=i,name=IND[i],direction=sign,
                           cut=np.nanquantile(sign*X[:,i],.8,method='linear'),auc=dirs[i]))
    return cols,log,direct

OPTIONS=dict(loss='log_loss',max_iter=100,learning_rate=.08,max_leaf_nodes=7,min_samples_leaf=80,
             l2_regularization=1.,max_bins=127,early_stopping=False,random_state=20261230)
def learner(X,y,cols):
    return HistGradientBoostingClassifier(**OPTIONS).fit(X[:,cols],y)
def predict(model,X,cols):
    return np.round(model.decision_function(X[:,cols]),10)
def fingerprint(x):
    return hashlib.sha256(np.asarray(x,dtype='<f8').tobytes()).hexdigest()
def summary(x,y):
    c=hist(x,y)
    a=moments(c)
    result=increment(*a)
    return dict(counts=c,moments=list(map(str,a)),I_pp=None if result is None else float(result))

def choose(prices,valid):
    price=np.vstack(prices)
    eligible=valid & np.isfinite(price[0])
    keep=eligible & (price[0]>0)
    ranked=np.where(np.isfinite(price),price,-1.)
    material=np.sum(ranked>=.01,axis=0)
    features=np.stack((material,np.min(ranked,axis=0),np.mean(ranked,axis=0),ranked[0]))
    cand=np.flatnonzero(keep)
    top=None
    if len(cand):
        order=np.lexsort(tuple(-np.round(f[cand],10) for f in features[::-1]))
        top=int(cand[order[0]])
    stats=dict(grid=len(valid),support=int(valid.sum()),eligible=int(eligible.sum()),positive=int(keep.sum()),
               material=int((eligible&(price[0]>=.01)).sum()),all_material=int((eligible&(material==len(prices))).sum()),
               selected_zero_based=top,selection_values=None if top is None else features[:,top].tolist(),
               components=None if top is None else [float(x) if np.isfinite(x) else None for x in price[:,top]],
               fallback=top is None)
    return top,stats

def optimise(scores,y,dates):
    rates=grid()
    assert rates.shape==(291467,6)
    u,a=np.unique(rates,return_inverse=True)
    a=a.reshape(rates.shape)
    q=cutoffs(scores,u)
    ts=q[a]
    accepted=np.all(np.diff(ts,axis=1)>0,axis=1)
    prices=[]
    for skip in (None,)+VALID:
        rows=np.ones(len(y),bool) if skip is None else dates!=skip
        stats=[]
        for event in (1,0):
            sub=np.sort(scores[(y==event)&rows])
            tails=(len(sub)-np.searchsorted(sub,q,side='left'))[a]
            stats += [tails.sum(axis=1)/len(sub),tails[:,3]/len(sub)]
            if skip is None:
                accepted &= tails[:,3]>=30
                if event:aggregate=tails.copy()
                else:aggregate+=tails
        if skip is None:
            cells=np.column_stack((len(y)-aggregate[:,0],-np.diff(aggregate,axis=1),aggregate[:,-1]))
            accepted &= cells.min(axis=1)>=.002*len(y)
        prices.append(increment(*stats))
    best,stats=choose(prices,accepted)
    t=list(rates[best]) if best is not None else list(NORMAL)
    r=t[3]
    same=[r+(1-r)*i for i in (.6,.35,.15)]+t[3:]
    middle=t.copy()
    middle[2]=(t[1]+r)/2
    rates_by_grade=dict(targeted=t,matched=same,middle=middle,ordinary=list(NORMAL))
    rules={k:dict(rates=v,cuts=cutoffs(scores,v).tolist()) for k,v in rates_by_grade.items()}
    return rules,stats

def build_indonesia(directory):
    X,r,dates=indonesia(directory,FIT+VALID)
    tr=np.isin(dates,FIT)
    assert tr.sum()==11911 and (~tr).sum()==8636
    mapping=decoding(r[tr])
    y=decode(r,mapping)
    cols,log,direct=screen(X[tr],y[tr])
    clf=learner(X[tr],y[tr],cols)
    scores=predict(clf,X[~tr],cols)
    vy=y[~tr]
    rules,stats=optimise(scores,vy,dates[~tr])
    grades=paired(scores,rules)
    grades['direct']=flags(X[~tr],direct).sum(1)
    v={k:summary(z,vy) for k,z in grades.items()}
    if not stats['fallback']:
        assert abs(stats['components'][0]-v['targeted']['I_pp'])<1e-10
    z=dict(source='10.17632/bsgrrzxsnp.2',mapping=mapping,fit_n=tr.sum(),fit_adverse=y[tr].sum(),
           valid_n=len(vy),valid_adverse=vy.sum(),options=OPTIONS,columns=cols,screened_out=log,flags=direct,
           validation_logit_sha256=fingerprint(scores),auc_validation=auc(scores,vy),rules=rules,search=stats,
           validation=v,feature_missing_train=np.isnan(X[tr][:,cols]).sum(axis=0))
    return z,clf,X[:,cols]

def tally_six(X,y):
    # Integer bit masks for the rows satisfying each flag. Count the rows above
    # four flags by a bit-sliced three-bit adder, independently checked below.
    masks=[]
    def bits(index):
        return int.from_bytes(np.packbits(index,bitorder='little').tobytes(),'little')
    for j,levels in enumerate(COOP_LEVELS):
        masks.append([bits(X[:,j]<c if j in (3,4) else X[:,j]>=c) for c in levels])
    D=np.random.Generator(np.random.PCG64(2026123001)).permutation(len(y))
    first=np.zeros(len(y),bool)
    first[D[:32115]]=True
    groups=[bits((y==event)&region) for region in (first,~first) for event in (1,0)]
    sizes=np.array([g.bit_count() for g in groups]).reshape(2,2)
    grid_levels=list(product(*COOP_LEVELS))
    t=np.empty((len(grid_levels),2,2,2),np.int64)
    subtotals=[{b:[int((b&g).bit_count()) for g in groups] for b in row} for row in masks]
    for i,c in enumerate(product(*masks)):
        a=b=d=0
        tot=[0]*4
        for j,bit in enumerate(c):
            carry=a&bit
            a ^= bit
            d |= b&carry
            b ^= carry
            v=subtotals[j][bit]
            for l in range(4):tot[l]+=v[l]
        t[i,:,:,0]=np.reshape(tot,(2,2))
        t[i,:,:,1]=np.reshape([(g&d).bit_count() for g in groups],(2,2))
    pooled=t.sum(axis=1)
    v=[pooled/sizes.sum(0)[None,:,None]]+[t[:,j]/sizes[j][None,:,None] for j in range(2)]
    prices=[increment(*z.reshape(-1,4).T) for z in v]
    best,stats=choose(prices,(pooled[:,:,1].min(axis=1)>=30))
    if best is None:best=grid_levels.index(FIXED)
    for idx in (0,best,len(grid_levels)-1,grid_levels.index(FIXED)):
        k=indicators(X,grid_levels[idx]).sum(1)
        for pos,subset in enumerate((first,~first)):
            mo=moments(hist(k[subset],y[subset]))
            assert np.allclose(list(map(float,mo)),v[pos+1][idx].ravel(),rtol=0,atol=1e-12)
    return grid_levels[best],stats,first

def build_coop(directory):
    X,r=cooperative(directory,False)
    mapping=decoding(r,True)
    y=decode(r,mapping)
    thresholds,stats,first=tally_six(X,y)
    rules=dict(fixed=FIXED,selected=thresholds)
    result={}
    for name,rule in rules.items():
        k=indicators(X,rule).sum(axis=1)
        result[name]=dict(pooled=summary(k,y),construction=summary(k[first],y[first]),
                          validation=summary(k[~first],y[~first]))
    if not stats['fallback']:
        price=result['selected']['pooled']['I_pp']
        assert abs(stats['components'][0]-price)<1.e-10
    return dict(source='10.17632/fr99jcnkxg.2',mapping=mapping,columns=COOP,rules=rules,
                training_n=len(y),training_adverse=int(y.sum()),missing=np.isnan(X).sum(0),
                seed=2026123001,construction_adverse=int(y[first].sum()),search=stats,development=result),X

def develop(raw):
    a,clf,xa=build_indonesia(raw)
    b,xb=build_coop(raw)
    return {'indonesia':a,'cooperative':b},clf,xa,xb
def run(raw,out):
    target=Path(out)
    target.mkdir(parents=True)
    z,*_=develop(raw)
    save(target/'lock.json',z)
    for key in z:
        print(key,z[key]['mapping'],z[key]['search'])
        print(z[key]['rules'])
    print('validation AUC',z['indonesia']['auc_validation'],'columns',len(z['indonesia']['columns']))
    print('sha256',sha(target/'lock.json'))
if __name__=='__main__':
    run(*sys.argv[1:3])
