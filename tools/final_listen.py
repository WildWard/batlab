"""The numbers of WildWard Listen 0.6.0 as it goes out: the recipes of Tests 18, 21 and 23 once more, with its final measurements and its final rule for bats already named.
Nothing is chosen here, it is a repetition with the finished program.

python tools/measure_library.py final ; python tools/final_listen.py [processes]      -> results/final_listen.json
"""
import json, os, sys, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
from collections import defaultdict
from multiprocessing import Pool
import numpy as np
import better_names as B
from name_a_few import load
NAMED_HERE, KS = 3.0, (0, 1, 2, 3)


def listen(E, F, y, tr, te, w=None, named=()):
    """As engine.Survey.suggest: species in the order they are offered (three buttons), and the shown probability of the first."""
    from sklearn.linear_model import LogisticRegression
    med = np.nanmedian(F[tr], 0); med = np.where(np.isfinite(med), med, 0); A = np.hstack([E, np.repeat(np.where(np.isfinite(F), F, med), 3, axis=1)])
    mu, sd = A[tr].mean(0), A[tr].std(0); sd[sd == 0] = 1; Z = (A[tr] - mu) / sd; _, s, V = np.linalg.svd(Z, full_matrices=False); V = V[s > 1e-6 * s[0]]
    m = LogisticRegression(max_iter=4000, C=.05, class_weight="balanced").fit(Z @ V.T, y[tr], sample_weight=w); P = m.predict_proba((A[te] - mu) / sd @ V.T); here = np.isin(m.classes_, list(named))
    if here.any() and not here.all(): P = P * np.where(here, NAMED_HERE, 1.0); P /= P.sum(1, keepdims=True)
    out = []
    for p in P:
        o = p.argsort()[::-1]; three = list(o[:3]); new = next((j for j in o if not here[j]), None)
        if here.any() and new is not None and new not in three: three[-1] = new
        out.append(([m.classes_[j] for j in three], float(p[o[0]])))
    return out


def job(a):
    warnings.filterwarnings("ignore"); what, p, d = a; g = job.d if hasattr(job, "d") else setattr(job, "d", None) or job.d
    if g is None:
        E, _, y, place, day = load(); g = job.d = E, np.load(B.W / "SEA_full_measured_final.npz")["F"].astype(float), y, place, day
    E, F, y, place, day = g; rows = []
    def add(tag, te, res, **extra):
        for i, (three, q) in zip(te, res): rows.append((tag, int(i), three[0] == y[i], y[i] in three, three[0].split()[0] == y[i].split()[0], q >= .7, *(extra[k][i] if isinstance(extra[k], dict) else extra[k] for k in extra)))
    if what == "known":
        from sklearn.model_selection import StratifiedKFold
        tr, te = list(StratifiedKFold(5, shuffle=True, random_state=p).split(E, y))[d]; te = te[np.isin(y[te], y[tr])]; add("places it knows", te, listen(E, F, y, tr, te)); return rows
    if what == "new":
        tr, te = B.split(place, p, 5)[d]; te = te[np.isin(y[te], y[tr])]; add("new places", te, listen(E, F, y, tr, te)); return rows
    rng = np.random.default_rng([25 if what == "some" else 21, sorted(set(place)).index(p), d]); h = np.flatnonzero(place == p); lib = np.flatnonzero(place != p); pool, test = {}, []
    for s in sorted(set(y[h])):
        ix = rng.permutation(h[y[h] == s])
        if len(ix) >= 4: pool[s] = ix[:3]; test += ix[3:].tolist()
    if not pool or what == "some" and len(pool) < 2: return rows
    names = sorted(pool); away = set(rng.choice(names, max(1, round(len(names) / 3)), replace=False)) if what == "some" and len(names) >= 3 else set(); test = np.array(test)
    for k in KS:
        own = np.array([i for s, v in pool.items() if s not in away for i in v[:k]], int); res = listen(E, F, y, np.r_[lib, own], test, np.r_[np.ones(len(lib)), np.full(len(own), 3.0)], set(y[own]))
        if what == "all":
            add(f"new place, {k} named", test, res); ok = [n for n, i in enumerate(test) if all(day[j] != day[i] for j in pool[y[i]])]; add(f"new place, {k} named, another day", test[ok], [res[n] for n in ok])
        else:
            add(f"a third not named yet, {k} named", test, res)
            for tag, sel in (("bats already named", [n for n, i in enumerate(test) if y[i] not in away]), ("newcomers", [n for n, i in enumerate(test) if y[i] in away])): add(f"a third not named yet, {k} named: {tag}", test[sel], [res[n] for n in sel])
    return rows


def main():
    _, _, y, place, _ = load(); ps = sorted(set(place)); jobs = [(w, s, f) for w in ("known", "new") for s in range(5) for f in range(5)] + [("all", p, d) for p in ps for d in range(20)] + [("some", p, d) for p in ps for d in range(15)]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as p: rows = sum(p.imap_unordered(job, jobs, chunksize=1), [])
    by, rng, out = defaultdict(lambda: defaultdict(list)), np.random.default_rng(25), {}
    for r in rows: by[r[0]][r[1]].append(r[2:6])
    for tag in sorted(by, key=lambda t: (t.split(",")[0], t)):
        ids = np.array(sorted(by[tag])); v = np.array([np.mean(by[tag][i], 0) for i in ids]); pl = place[ids]; q = sorted(set(pl)); w = {a: np.flatnonzero(pl == a) for a in q}; D = [np.concatenate([w[q[j]] for j in rng.integers(0, len(q), len(q))]) for _ in range(2000)]; R = [rng.integers(0, len(v), len(v)) for _ in range(2000)]
        ci = lambda c, X: [round(float(np.percentile([v[x, c].mean() for x in X], z)), 3) for z in (2.5, 97.5)]; sure = [a[0] for i in by[tag] for a in by[tag][i] if a[3]]
        out[tag] = {"right": round(float(v[:, 0].mean()), 3), "over recordings": ci(0, R), "over places": ci(0, D), "among the three": round(float(v[:, 1].mean()), 3), "among the three, over places": ci(1, D), "right genus": round(float(v[:, 2].mean()), 3), "genus, over places": ci(2, D),
                    "shown 70% or more": round(float(v[:, 3].mean()), 3), "right when shown 70% or more": round(float(np.mean(sure)), 3) if sure else None, "recordings": len(ids), "species": len(set(y[ids])), "places": len(q)}
    (B.ROOT / "results/final_listen.json").write_text(json.dumps(out, indent=1), encoding="utf8"); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
