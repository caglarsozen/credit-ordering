"""Pre-assessment tests on synthetic records and calibration summaries only."""
import numpy as np,sys
from cohorts import load
from geometry import hist,increment,moments,domain
from prices import report
from stability import block,iut,resample
from check_math import check
from fractions import Fraction as F

def run(x,y):
    check()
    a,b=load(x),load(y)
    c=[t['counts'] for t in a['indonesia']['validation'].values()]
    c.extend(t['counts'] for t in b['validation'].values())
    c.extend(t['pooled']['counts'] for t in a['cooperative']['development'].values())
    h=[[24,0,18,9,3,3,3],[32,0,18,7,1,1,1]]
    c.extend([h,[[24,18,0,9,3,3,3],[32,18,0,7,1,1,1]]])
    for j,row in enumerate(c):
        w=report(row,True)
        a=moments(row)
        if domain(*a):
            v=block(row)
            for name,d in [('strict',0),('material',F(1,100))]:
                segment=v[name]
                assert (segment is not None and segment['distance']==0)==(increment(*a)>0 if d==0 else increment(*a)>=d)
            if sum(row[0])<500:
                candidates=[]
                for s in range(3*sum(row[0])):
                    I=increment(F(s,sum(row[0])),*a[1:])
                    if I is not None and I>=F(1,100):candidates.append(s)
                assert candidates==([] if v['material'] is None else list(range(v['material']['first'],v['material']['last']+1)))
        zz=iut(row)
        print(j,w['case'],None if not w['pp'] else w['pp']['I'],zz['gradient_check'])
    z=np.repeat(np.arange(7),np.array(h[0]))
    q=np.repeat(np.arange(7),np.array(h[1]))
    grades={'targeted':np.r_[z,q],'matched':np.r_[z,q],'middle':np.r_[z,q]}
    yy=np.repeat([1,0],60)
    assert hist(grades['matched'],yy)==h
    o,m,p=resample(grades,yy,np.random.default_rng(55),reps=75)
    assert all(n['greater']['n']==0 for n in m.values())
    assert all(np.allclose(r,p['matched'],equal_nan=True) for r in p.values())
    print('pass: exact integer bounds, grad checks, paired multinomial and ordered LP')
if __name__=='__main__':run(*sys.argv[1:3])
