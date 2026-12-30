"""Deterministic design check from theoretical normal laws. No credit records."""
import sys, numpy as np
from scipy.special import ndtri,ndtr
from scipy.optimize import brentq
from itertools import product
from geometry import domain, gates, increment
from fractions import Fraction as F
from pathlib import Path
import csv

def grid():
    return np.array([z for z in product([.35,.45,.55,.65,.75,.85,.95],
        [.20,.25,.30,.35,.40,.45,.50,.55,.60,.65],
        [.10,.15,.20,.25,.30,.35,.40,.45,.50],
        [.03,.04,.05,.06,.07,.08,.09,.10,.11,.12,.13,.14,.15,.16,.18,.20,.22,.24],
        [.01,.02,.03,.04,.05,.06,.07,.08,.09,.10,.11,.12,.14,.16,.18,.20],
        [.0025,.005,.01,.015,.02,.03,.04,.05,.06,.07,.08,.10,.12,.14,.16])
        if all(x>y+1.e-5 for x,y in zip(z,z[1:])) and sum(z)<2.7])
def demo():
    assert increment(F(9,5),F(3,20),F(6,5),F(1,20))==F(19,971)
    G=grid()
    print('Number of fixed synthetic designs',len(G))
    u,a=np.unique(G,return_inverse=True)
    a=a.reshape(G.shape)
    for base in (.10,.20):
        for auc in (.50,.525,.55,.575,.60,.625,.65,.70,.75,.80):
            d=ndtri(auc)*np.sqrt(2)
            t=np.array([brentq(lambda z: base*ndtr(d-z)+(1-base)*ndtr(-z)-y,-12,12) for y in u])
            p=ndtr(d-t)[a];q=ndtr(-t)[a]
            args=(p.sum(1),p[:,3],q.sum(1),q[:,3])
            I=increment(*args)
            best=np.nanargmax(I) if np.isfinite(I).any() else 0
            print(base, auc, int(np.sum(np.isfinite(I))),int(np.sum(I>0)),int(np.sum(I>=.01)), round(I[best],6), G[best].tolist())
if __name__=='__main__':demo()
