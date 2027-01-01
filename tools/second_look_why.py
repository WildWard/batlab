"""Test 32, looked at after the result and deciding nothing: where does it stop, and is it the marks or the program?
How many marked bats are taken for "not a bat" after 100 to 1,000 random answers from the same site, and what these passes look like to the measurements."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import sys, warnings
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import junk_pages as P


def go(job):
    warnings.filterwarnings("ignore")
    pl, r = job; E, F, y = P.site(pl); X = np.hstack([E, np.repeat(F, 3, axis=1)]); rng = np.random.default_rng([33, P.PL.index(pl), r]); o = rng.permutation(len(y)); test, pool = o[:1000], o[1000:]; res = []
    for n in (100, 200, 400, 1000):
        q = P.chance(X, y, pool[:n], test); t = y[test]; res += [(q[t == 1] < .5).mean(), (q[t == 0] >= .5).mean()]
    clear = np.isfinite(F[test, 0]); lost = (t == 1) & (q < .5); kept = (t == 1) & (q >= .5)   # after 1,000 answers
    return pl, res + [clear[lost].mean(), clear[kept].mean(), clear[t == 0].mean()]


if __name__ == "__main__":
    with Pool(5) as p: R = p.map(go, [(pl, r) for pl in P.PL for r in range(8)])
    print("site | bats lost, others kept after 100, 200, 400, 1000 answers | clear call in: lost bats, kept bats, others")
    for pl in P.PL: print(pl, np.round(np.mean([v for q, v in R if q == pl], 0), 3).tolist())
