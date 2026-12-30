"""Second evaluation of the primary score from tree nodes and the source CSV.
Uses the same fitting library. No use of its prediction method in the reconstruction.
"""
from pathlib import Path
import sys,csv,zipfile,io,hashlib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from cohorts import load,save
from acquire import member,check
from fractions import Fraction as F

def rawdata(folder,indices):
    xn=[];yn=[];times=[]
    with zipfile.ZipFile(Path(folder)/'indonesia.zip') as z:
        check(z,'indonesia')
        with z.open(member(z,'Indonesia Fintech dataset.csv')) as f:
            reader=csv.reader(io.TextIOWrapper(f,encoding='utf-8-sig',newline=''))
            cols=next(reader)
            ids=[cols.index('Numeric-'+str(k+1)) for k in indices]
            for row in reader:
                t=int(row[-1].replace('-',''))
                if not(201901<=t<=201903 or 201907<=t<=201909 or 202001<=t<=202004):continue
                yn.append(int(row[-2]))
                times.append(t)
                xn.append([np.nan if row[j] in ('','NA') else float(row[j]) for j in ids])
    return np.asarray(xn,float),np.array(yn),np.array(times)

def direct(clf,X):
    vals=np.full(len(X),float(clf._baseline_prediction[0,0]))
    leaves=0
    for trees in clf._predictors:
        assert len(trees)==1
        nodes=trees[0].nodes
        stack=[(0,np.arange(len(X)))]
        visited=0
        while stack:
            i,positions=stack.pop()
            node=nodes[i]
            if node['is_leaf']:
                leaves+=1
                vals[positions]+=node['value']
                visited+=len(positions)
                continue
            assert not node['is_categorical']
            v=X[positions,int(node['feature_idx'])]
            left=np.where(np.isnan(v),bool(node['missing_go_to_left']),v<=node['num_threshold'])
            stack.append((int(node['left']),positions[left]))
            stack.append((int(node['right']),positions[~left]))
        assert visited==len(X)
    return vals,leaves
def run(raw,lock,outcomes,out):
    lock=load(lock)['indonesia']
    results=load(outcomes)
    root=Path(out)
    root.mkdir(parents=True)
    X,y,t=rawdata(raw,lock['columns'])
    # The primary reader is pandas. If the parser settings round a boundary
    # differently, diagnose the two conversions before judging a disagreement.
    tr=t<=201903
    val=(t>201903)&(t<202001)
    final=t>=202001
    clf=HistGradientBoostingClassifier(**lock['options']).fit(X[tr],y[tr])
    scores,leaves=direct(clf,X)
    err=float(np.max(abs(clf.decision_function(X)-scores)))
    assert err<1.e-12
    fitted=np.round(scores,10)
    def digest(x):
        return hashlib.sha256(np.asarray(x,dtype='<f8').tobytes()).hexdigest()
    checkval=digest(fitted[val])==lock['validation_logit_sha256']
    checktest=digest(fitted[final])==results['audit']['logit_sha']
    print('Independent text conversion and manual traversal',leaves,err,checkval,checktest)
    details=[]
    for name,z in lock['rules'].items():
        k=np.column_stack([fitted>=cut for cut in z['cuts']]).sum(1)
        for label,mask in [('validation',val),('all',final)]+[('2020-0'+str(j),t==202000+j) for j in range(1,5)]:
            cells=[[int(((y==e)&mask&(k==j)).sum()) for j in range(7)] for e in (1,0)]
            old=(lock['validation'][name] if label=='validation' else results['assessment'][label][name])['counts']
            details.append([name,label,cells==old,np.abs(np.array(cells)-old).sum()])
    print('Verified',sum(row[2] for row in details),'of',len(details))
    save(root/'trees.json',dict(leaves=leaves,trees=len(clf._predictors),peak_error=err,
       validation_scores=checkval,test_scores=checktest,counts=details))
    assert checkval and checktest and all(row[2] for row in details)
if __name__=='__main__':run(*sys.argv[1:5])
