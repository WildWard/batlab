"""Test 31, looked at after the result and deciding nothing: how many bats lie on page 1, 2, 3 and so on, when a bad page does not end the run."""
import os, sys, warnings
from pathlib import Path
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, junk_pages as P
from multiprocessing import Pool
def go(job):
    warnings.filterwarnings("ignore"); pl,r=job; E,F,y=P.site(pl); rng=np.random.default_rng([31,P.PL.index(pl),r]); st=P.first(y,rng); X=np.hstack([E,np.repeat(F,3,axis=1)])
    said=np.full(len(y),-1); said[st]=y[st]; n=[]
    for _ in range(22):
        todo=np.flatnonzero(said<0); pg=todo[np.argsort(P.chance(X,said,np.flatnonzero(said>=0),todo),kind='stable')[:40]]; n.append(int(y[pg].sum())); said[pg]=y[pg]
    return pl,n
if __name__=="__main__":
    with Pool(8) as p: R=p.map(go,[(pl,r) for pl in P.PL for r in range(8)])
    for pl in P.PL: print(pl,"bats per page of 40, mean of 8 runs:",np.round(np.mean([n for q,n in R if q==pl],0),1).tolist())
