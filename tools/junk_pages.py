"""Test 31: pages of what is probably no bat (rules: PROTOCOL_PAGES.md). Needs data/jambi/bat_or_not.npz from tools/is_it_a_bat.py.

python tools/junk_pages.py      results/junk_pages.json and the screen, about a minute or two
"""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import json, sys, time, warnings
from multiprocessing import Pool
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(HERE / "tools"), str(HERE.parent / "wildward-listen")]
import jambi_test as J
PL, RUNS, FIRST, PAGE, MOST = ("BP1", "BP2", "BP3"), 20, 25, 40, 4


def site(pl):
    z = np.load(J.J / "bat_or_not.npz"); rows = json.loads(str(z["rows"])); ix = np.array([J.place(r[0]) == pl for r in rows])
    return z["E"][ix], z["F"][ix], np.array([r[2] for r in rows])[ix]


def first(y, rng):
    order = rng.permutation(len(y)); n = FIRST
    while min((y[order[:n]] == k).sum() for k in (0, 1)) < 3: n += 1
    return order[:n]


def chance(X, y, ix, todo):
    """how likely each pass of todo is a bat, after the answers y of the passes ix"""
    return J.model().fit(X[ix], y[ix]).predict_proba(X[todo])[:, 1]


def pages(y, rank, start, rng, miss=0.0):
    """rank(said, todo): the order of todo, least bat-like first"""
    said, known = np.full(len(y), -1), list(start); said[start] = y[start]
    todo = np.setdiff1d(np.arange(len(y)), start); bats, others = (y[todo] == 1).sum(), (y[todo] == 0).sum(); n = cleared = risk = lost = 0; per_page = []
    while len(todo):
        page = todo[rank(said, todo)[:PAGE]]; b = page[y[page] == 1]; seen = b[rng.random(len(b)) >= miss]; n += 1; per_page.append(int(len(b)))
        if len(seen) > MOST: break
        said[page] = 0; said[seen] = 1; cleared += len(page) - len(b); risk += len(b); lost += len(b) - len(seen); todo = np.setdiff1d(todo, page)
    return {"cleared": cleared / others, "at_risk": risk / bats, "lost": lost / bats, "pages": n, "bats_per_page": per_page}


def one(job):
    warnings.filterwarnings("ignore")
    pl, r = job; E, F, y = site(pl); rng = np.random.default_rng([31, PL.index(pl), r]); start = first(y, rng)
    X, M = np.hstack([E, np.repeat(F, 3, axis=1)]), F; out = {}
    learned = lambda A: lambda said, todo: np.argsort(chance(A, said, np.flatnonzero(said >= 0), todo), kind="stable")
    shuffle = rng.permutation(len(y)); plain = np.isfinite(F[:, 0]) * len(y) + shuffle      # nothing measured first (narrower than the "unclear" of the app), otherwise by chance
    out["Listen"] = pages(y, learned(X), start, np.random.default_rng(r)); out["measurements"] = pages(y, learned(M), start, np.random.default_rng(r))
    out["no clear call first"] = pages(y, lambda said, todo: np.argsort(plain[todo]), start, np.random.default_rng(r))
    out["tired user"] = pages(y, learned(X), start, np.random.default_rng(r), .5)
    order = np.concatenate([start, rng.permutation(np.setdiff1d(np.arange(len(y)), start))]); out["left out today"] = {}
    for n in (25, 50, 100, 200):
        k = max(n, len(start)); p = chance(X, y, order[:k], order[k:]); t = y[order[k:]]; out["left out today"][n] = [float((p[t == 1] < .5).mean()), float((p[t == 0] < .5).mean())]
    return pl, out


def groups(pl):
    from listen.engine import Survey
    E, F, y = site(pl); s = Survey.__new__(Survey); s.emb, s.passes = E, [{} for _ in y]; s.cluster(); c = np.array([p["cluster"] for p in s.passes])
    good = [g for g in np.unique(c) if (c == g).sum() >= 10 and y[c == g].mean() <= .1]; in_ = np.isin(c, good)
    return {"groups": int(c.max() + 1), "good_groups": len(good), "cleared": float(in_[y == 0].mean()), "at_risk": float(in_[y == 1].mean())}


if __name__ == "__main__":
    t = time.time(); got = {p: [] for p in PL}
    with Pool(8) as pool:
        for pl, o in pool.imap_unordered(one, [(p, r) for p in PL for r in range(RUNS)]): got[pl].append(o)
    out = {"runs": RUNS, "sites": {}}
    for pl in PL:
        g = got[pl]; s = out["sites"][pl] = {}
        for m in ("Listen", "measurements", "no clear call first", "tired user"):
            s[m] = {k: round(float(np.mean([o[m][k] for o in g])), 3) for k in ("cleared", "at_risk", "lost", "pages")} | {
                "cleared, worst and best run": [round(f(o[m]["cleared"] for o in g), 3) for f in (min, max)], "at_risk, worst run": round(max(o[m]["at_risk"] for o in g), 3)}
        s["left out today"] = {n: {"bats": round(float(np.mean([o["left out today"][n][0] for o in g])), 3), "others": round(float(np.mean([o["left out today"][n][1] for o in g])), 3)} for n in (25, 50, 100, 200)}
        s["groups of today, by somebody who knows everything"] = groups(pl)
        L, N = s["Listen"], s["no clear call first"]; s["passes"] = {"60% cleared": L["cleared"] >= .6, "5% at risk": L["at_risk"] <= .05, "10 points more": L["cleared"] - N["cleared"] >= .1}
    out["goes into Listen"] = all(all(s["passes"].values()) for s in out["sites"].values()); out["seconds"] = round(time.time() - t)
    (HERE / "results/junk_pages.json").write_text(json.dumps(out, indent=1), encoding="utf8"); print(json.dumps(out, indent=1))
