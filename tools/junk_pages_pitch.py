"""Test 31, looked at after the result and deciding nothing: the share of marked bats taken for "not a bat", when a pass has to match the expert's box in time AND in pitch (3 kHz margin, as in Test 17)."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import json, sys, warnings
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import junk_pages as P, jambi_test as J


def kinds(pl):
    """for every pass of the site: does its pitch lie in one of the bat boxes it overlaps, and do its calls count as clear in Listen"""
    from listen import calls
    z = np.load(J.J / "bat_or_not.npz"); T, R = J.tags(), J.recs(); box, clear = [], []
    for f, i, k in json.loads(str(z["rows"])):
        if J.place(f) != pl: continue
        p = R[f]["passes"][i]; box.append(any(J.is_bat(t) and J.in_box(p, t) for t in T.get(f, []) if min(p[1], t["b"]) > max(p[0], t["a"]))); clear.append(calls.sound_type(p[4])["type"] != "unclear")
    return np.array(box), np.array(clear)


def go(job):
    warnings.filterwarnings("ignore"); pl, r = job; E, F, y = P.site(pl); box, clear = kinds(pl); X = np.hstack([E, np.repeat(F, 3, axis=1)]); rng = np.random.default_rng([34, P.PL.index(pl), r]); o = rng.permutation(len(y)); out = []
    for n in (25, 100, 200):
        rest = o[n:]; q = P.chance(X, y, o[:n], rest) if min(y[o[:n]].sum(), n - y[o[:n]].sum()) >= 3 else None
        if q is None: out += [np.nan] * 4; continue
        lost = lambda m: (q[m[rest]] < .5).mean(); out += [lost(y == 1), lost((y == 1) & box), lost((y == 1) & ~box), lost((y == 1) & box & clear)]
    return pl, out + [box[y == 1].mean()]


if __name__ == "__main__":
    with Pool(5) as p: R = p.map(go, [(pl, r) for pl in P.PL for r in range(10)])
    print("site | lost after 25, 100, 200 answers: all marked, right pitch, other pitch, right pitch and clear calls | share of marked at the right pitch"); A = []
    for pl in P.PL: v = np.nanmean([v for q, v in R if q == pl], 0); A.append(v); print(pl, np.round(v, 3).tolist())
    print("mean", np.round(np.mean(A, 0), 3).tolist())
