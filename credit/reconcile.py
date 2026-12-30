"""Read aggregate R reconstructions only after independent calculation."""
from pathlib import Path
from cohorts import load,save
import sys,csv
def rows(p):
    with p.open(encoding='utf8') as f:return list(csv.DictReader(f))
def run(source,rebuilt,lock,aux,dest):
    source=Path(source);r=Path(rebuilt);out=Path(dest)
    out.mkdir(parents=True)
    base=load(lock);extra=load(aux)
    file=source/'post'/'all_results.csv'
    result={(t['archive'],t['period'],t['grade']):t for t in rows(file)}
    rebuilt=rows(r/'counts_prices.csv')
    assert len(rebuilt)==79 and len(result)==138
    countcols=[t+str(i) for t in 'PQ' for i in range(7)]
    columns=['m','p','n','q','G1','G2','G3','G4','N_pp','M_pp','J_pp','I_pp']
    discrepancies=[];maximum=0;checked=0;seen=set()
    for x in rebuilt:
        k=x['dataset'],x['group'],x['rule']
        assert k not in seen
        seen.add(k)
        y=result[k]
        for name in countcols:
            if int(x[name])!=int(y[name]):discrepancies.append([k,name,x[name],y[name]])
        expected='OUT' if y['registered_case']=='outside' else y['registered_case']
        if x['region']!=expected:discrepancies.append([k,'case',x['region'],expected])
        for name in columns:
            if x[name]=='NA':
                assert name.endswith('_pp') and expected=='OUT'
                continue
            error=abs(float(x[name])-float(y[name]))
            checked+=1
            maximum=max(maximum,error)
            if error>=1.e-9:discrepancies.append([k,name,x[name],y[name]])
    def countcheck(row,target):
        if [int(row[k]) for k in countcols]!=sum(target['counts'],[]):
            discrepancies.append([row['rule'],'development',row['group']])
    for row in rows(r/'cooperative_training_counts_prices.csv'):
        countcheck(row,base['cooperative']['development'][row['rule']]['pooled'])
    for row in rows(r/'calibration_counts_prices.csv'):
        if row['group']!='all':continue
        t=row['rule']
        countcheck(row,base['indonesia']['validation'][t] if t=='direct' else extra['validation'][t.removeprefix('limited_')])
    flags=rows(r/'training_audit.csv')
    assert all(x[k]=='TRUE' for x in flags for k in ('direction_agrees','auc_agrees','cut_agrees'))
    paired=rows(r/'paired_checks.csv')
    matched=[x for x in paired if x['rule'] in ('limited_matched','limited_middle')]
    assert len(matched)==44
    assert all(int(x[k])==0 for x in matched for k in ('n_H_mismatch','n_ge5_mismatch','n_ge6_mismatch'))
    ordinary=[x for x in paired if x['rule']=='limited_ordinary' and x['group']=='all']
    assert len(ordinary)==2
    ordinary_disagreements={k:sum(int(x[k]) for x in ordinary) for k in ('n_H_mismatch','n_ge5_mismatch','n_ge6_mismatch')}
    assert max(abs(float(x['moment_identity_error'])) for x in paired)<1.e-12
    margins=rows(r/'calibration_audit.csv')
    assert max(abs(float(x['cut_diff'])) for x in margins)<1.e-12
    summary=dict(histograms=len(rebuilt),cells=len(rebuilt)*14,numeric_comparisons=checked,max_gap=maximum,
                 training_checks=len(flags),paired_checks=len(matched),ordinary_differences=ordinary_disagreements,quantile_checks=len(margins),
                 disagreements=len(discrepancies),differences=discrepancies)
    save(out/'R_audit.json',summary)
    print(str(summary)[:960])
    assert not discrepancies
if __name__=='__main__':run(*sys.argv[1:6])
