"""Parse disjoint periods. Never impute outcomes."""
from pathlib import Path
import io,zipfile,hashlib,json
import numpy as np
import pandas as pd
from acquire import check,member

FIT=('2019-01','2019-02','2019-03')
VALID=('2019-07','2019-08','2019-09')
TEST=('2020-01','2020-02','2020-03','2020-04')
SKIP=('2019-04','2019-05','2019-06','2019-10','2019-11','2019-12')
MONTHS=sorted(FIT+VALID+TEST+SKIP)
IND=['Numeric-'+str(i) for i in range(1,357)]
COOP=['hzk_max_dpd_3_lata_przed','hzk_cnt_dpd_powyzej_0_dni_3_lata_przed',
      'bik_cnt_zapytania','staz_ze_skok_mce','dochod_mce_sum','pozyczki_cnt_wyplaty_ost_12m']
COOP_LEVELS=((5,10,15,20,30,45,60),(2,4,6,8,10,12,18),(1,2,3,4),
             (12,24,36,48,60),(1000,1300,1500,1800,2100),(1,2,3,4))
FIXED=(30,10,2,24,1300,2)
NORMAL=(.60,.35,.20,.10,.05,.02)

def sha(p):
    with Path(p).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def default(x):
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,np.ndarray):return x.tolist()
    raise TypeError(str(type(x)))
def serial(z):
    return json.dumps(z,indent=2,sort_keys=True,ensure_ascii=False,default=default,allow_nan=False)+'\n'
def save(p,z):
    with Path(p).open('x',encoding='utf8',newline='\n') as f:
        f.write(serial(z))
def load(p):
    return json.loads(Path(p).read_text(encoding='utf8'))
def clean(frame,names):
    X=frame[names].apply(pd.to_numeric,errors='raise').to_numpy(dtype=np.float64,copy=True)
    X[~np.isfinite(X)]=np.nan
    return X

def indonesia(directory,months):
    assert set(months)<=set(MONTHS)
    # Isolate physical rows before parsing any class. Month is the last field.
    allowed={('"'+m+'"').encode() for m in months}
    with zipfile.ZipFile(Path(directory)/'indonesia.zip') as z:
        check(z,'indonesia')
        with z.open(member(z,'Indonesia Fintech dataset.csv')) as src:
            block=io.BytesIO()
            block.write(src.readline())
            total=0
            for row in src:
                total+=1
                if row.rstrip(b'\r\n').rsplit(b',',1)[-1] in allowed:
                    block.write(row)
            assert total==82492
    block.seek(0)
    frame=pd.read_csv(block,usecols=IND+['class','Month'],dtype={'class':str,'Month':str},low_memory=False)
    assert set(frame.Month)==set(months) and set(frame.columns)==set(IND+['class','Month'])
    assert not frame['class'].isna().any()
    raw=frame['class'].str.strip().str.casefold().to_numpy(dtype=str)
    return clean(frame,IND),raw,frame['Month'].to_numpy(dtype=str)

def decoding(y,loan=False):
    labels,counts=np.unique(y,return_counts=True)
    assert len(labels)==2
    if loan:
        positive={'true','1','1.0','yes','tak','default','bad'}
        negative={'false','0','0.0','no','nie','non-default','good'}
        assert len(positive&set(labels))==len(negative&set(labels))==1,labels
        event=next(iter(positive&set(labels)))
    else:
        adverse={'bad','npl','non-performing','non performing','default','macet','failure'}
        if adverse&set(labels):
            assert len(adverse&set(labels))==1
            event=next(iter(adverse&set(labels)))
        else:
            assert counts.min()<counts.max()
            event=labels[counts.argmin()]
    return {'adverse':str(event),'other':str(next(x for x in labels if x!=event))}

def decode(y,mapping):
    assert set(y)==set(mapping.values()),sorted(set(y))
    return (y==mapping['adverse']).astype(int)
def totals(directory,mapping):
    with zipfile.ZipFile(Path(directory)/'indonesia.zip') as z:
        check(z,'indonesia')
        with z.open(member(z,'Indonesia Fintech dataset.csv')) as f:
            data=pd.read_csv(f,usecols=['class','Month'],dtype=str)
    assert len(data)==82492 and set(data.Month)==set(MONTHS) and not data.isna().any().any()
    y=decode(data['class'].str.strip().str.casefold().to_numpy(),mapping)
    return {'overall_n':len(y),'overall_adverse':int(y.sum()),'rate':float(y.mean()),
            'article_fraction':.195,'within_half_point':bool(abs(y.mean()-.195)<=.005),
            'months':{s:int(sum(data.Month==s)) for s in MONTHS}}
def cooperative(directory,is_test):
    name='test set.csv' if is_test else 'training set.csv'
    with zipfile.ZipFile(Path(directory)/'cooperative.zip') as z:
        check(z,'cooperative')
        with z.open(member(z,name)) as f:
            d=pd.read_csv(f,usecols=COOP+['flaga_default'],dtype={'flaga_default':str},low_memory=False)
    assert len(d)==(27529 if is_test else 64230)
    assert not d['flaga_default'].isna().any()
    return clean(d,COOP),d['flaga_default'].str.strip().str.casefold().to_numpy(dtype=str)

def indicators(X,t):
    return np.column_stack([X[:,j]<c if j in (3,4) else X[:,j]>=c for j,c in enumerate(t)])
def flags(X,items):
    return np.column_stack([X[:,i['index']]*i['direction']>=i['cut'] for i in items])
def cutoffs(scores,rates):
    return np.quantile(scores,1-np.asarray(rates),method='linear')
def grade(scores,t):
    assert np.all(np.diff(t)>=0)
    return np.searchsorted(np.asarray(t),scores,side='right')
def paired(scores,rules):
    z={key:grade(scores,r['cuts']) for key,r in rules.items()}
    for name in ('matched','middle'):
        for j in (4,5,6):
            assert np.array_equal(z[name]>=j,z['targeted']>=j)
    return z
def overlap(a,b):
    # Exact matches count feature profiles, not borrower identities.
    def keys(m):
        v=np.array(m,dtype='<f8',copy=True,order='C')
        v[v==0]=0
        v[np.isnan(v)]=np.nan
        return [hashlib.sha256(row.tobytes()).digest() for row in v]
    x,y=keys(a),keys(b)
    seen=set(x)
    return dict(development_rows=len(x),test_rows=len(y),development_distinct=len(seen),
                test_distinct=len(set(y)),test_profiles_seen_in_development=len(seen&set(y)),
                test_rows_with_seen_profile=sum(s in seen for s in y))
