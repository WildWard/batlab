"""Test 21: how good is Listen at a new place once its user has named a few bats there? (rules: PROTOCOL_BETTER.md)

python tools/name_a_few.py [processes]      -> results/name_a_few.json
"""
import json, os, sys, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
from collections import defaultdict
from multiprocessing import Pool
import numpy as np
import better_names as B
DRAWS, KS = 20, (0, 1, 2, 3)


def load():
    B.INPUTS = ()      # only what Listen uses today: Perch's summary and the measured calls
    X, F, y, place, uid = B.data()
    man = {m["uid"]: m for m in json.loads((B.D / "manifest.json").read_text(encoding="utf8"))}
    raw = {r["chirovox"]: r for f in (B.ROOT / "raw").glob("*.json") for r in json.loads(f.read_text(encoding="utf8"))}
    return X["plain12"]["M"], F, y, place, np.array([raw[u]["date"] for u in uid])


def job(a):
    warnings.filterwarnings("ignore")
    from sklearn.linear_model import LogisticRegression
    p, draw = a; E, F, y, place, day = job.data if hasattr(job, "data") else setattr(job, "data", load()) or job.data
    rng = np.random.default_rng([21, sorted(set(place)).index(p), draw]); here = np.flatnonzero(place == p); lib = np.flatnonzero(place != p); pool, test = {}, []
    for s in sorted(set(y[here])):
        ix = rng.permutation(here[y[here] == s])
        if len(ix) >= 4: pool[s] = ix[:3]; test += ix[3:].tolist()
    out = []
    if len(pool) < 1: return out
    test = np.array(test)
    for k in KS:
        own = np.array([i for v in pool.values() for i in v[:k]], int)
        for way, tr, w in (("library and labels", np.r_[lib, own], np.r_[np.ones(len(lib)), np.full(len(own), 3.0)]), ("labels alone", own, np.ones(len(own)))):
            if way == "labels alone" and (k == 0 or len(pool) < 2): continue
            med = np.nanmedian(F[tr], 0); med = np.where(np.isfinite(med), med, 0); A = np.hstack([E, np.repeat(np.where(np.isfinite(F), F, med), 3, axis=1)])
            mu, sd = A[tr].mean(0), A[tr].std(0); sd[sd == 0] = 1; A = (A - mu) / sd
            _, sv, V = np.linalg.svd(A[tr], full_matrices=False); V = V[sv > 1e-6 * sv[0]]
            m = LogisticRegression(max_iter=4000, C=.05, class_weight="balanced").fit(A[tr] @ V.T, y[tr], sample_weight=w); P = m.predict_proba(A[test] @ V.T); order = (-P).argsort(1)
            for i, o in zip(test, order):
                out.append((way, k, int(i), bool(m.classes_[o[0]] == y[i]), bool(y[i] in m.classes_[o[:3]]), bool(all(day[j] != day[i] for j in pool[y[i]])), bool(y[i] in set(y[lib])), bool(m.classes_[o[0]].split()[0] == y[i].split()[0])))
    return out


def main():
    E, F, y, place, day = load(); ps = sorted(set(place))
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as p: rows = sum(p.map(job, [(q, d) for q in ps for d in range(DRAWS)], chunksize=2), [])
    rng = np.random.default_rng(21); out = {"places": len({place[r[2]] for r in rows}), "species": len({y[r[2]] for r in rows}), "recordings": len({r[2] for r in rows}),
                                           "share of the test the library knows": round(float(np.mean([r[6] for r in rows if r[:2] == ("library and labels", 0)])), 3)}
    for label, only in (("all", lambda r: True), ("another day than the named ones", lambda r: r[5]), ("species the library knows", lambda r: r[6])):
        res = {}
        for way in ("library and labels", "labels alone"):
            for k in KS:
                by = defaultdict(list)
                for r in rows:
                    if r[0] == way and r[1] == k and only(r): by[r[2]].append((r[3], r[4], r[7]))
                if not by: continue
                ids = sorted(by); v = np.array([np.mean(by[i], 0) for i in ids]); pl = place[ids]; q = sorted(set(pl)); where = {a: np.flatnonzero(pl == a) for a in q}
                ci = lambda draws: [round(float(np.percentile([v[d, 0].mean() for d in draws], c)), 3) for c in (2.5, 97.5)]
                res[f"{way}, {k} named"] = {"right": round(float(v[:, 0].mean()), 3), "over recordings": ci([rng.integers(0, len(v), len(v)) for _ in range(1000)]), "over places": ci([np.concatenate([where[q[j]] for j in rng.integers(0, len(q), len(q))]) for _ in range(1000)]),
                                           "among the first three": round(float(v[:, 1].mean()), 3), "right genus": round(float(v[:, 2].mean()), 3), "recordings": len(ids)}
        out[label] = res
    (B.ROOT / "results/name_a_few.json").write_text(json.dumps(out, indent=1), encoding="utf8"); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
