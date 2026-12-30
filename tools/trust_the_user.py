"""Test 22: how much should Listen trust the labels its user gave at this place? (rules: PROTOCOL_BETTER.md)

python tools/trust_the_user.py [processes]      -> results/trust_the_user.json
"""
import json, os, sys, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
from collections import defaultdict
from multiprocessing import Pool
import numpy as np
import better_names as B
from name_a_few import load
DRAWS, KS, WEIGHTS, BOOSTS, TODAY = 15, (1, 2, 3), (1, 3, 10, 30), (1, 3, 10, 30, 100), (3, 1)


def job(a):
    warnings.filterwarnings("ignore")
    from sklearn.linear_model import LogisticRegression
    p, draw = a; E, F, y, place, day = job.data if hasattr(job, "data") else setattr(job, "data", load()) or job.data
    rng = np.random.default_rng([22, sorted(set(place)).index(p), draw]); here = np.flatnonzero(place == p); lib = np.flatnonzero(place != p); pool, test = {}, []
    for s in sorted(set(y[here])):
        ix = rng.permutation(here[y[here] == s])
        if len(ix) >= 4: pool[s] = ix[:3]; test += ix[3:].tolist()
    if len(pool) < 2: return []
    names = sorted(pool); away = max(1, round(len(names) / 3)) if len(names) >= 3 else 0; unnamed = set(rng.choice(names, away, replace=False)) if away else set()
    test, out, known = np.array(test), [], set(y[lib])
    for k in KS:
        own = np.array([i for s, v in pool.items() if s not in unnamed for i in v[:k]], int); tr = np.r_[lib, own]
        med = np.nanmedian(F[tr], 0); med = np.where(np.isfinite(med), med, 0); A = np.hstack([E, np.repeat(np.where(np.isfinite(F), F, med), 3, axis=1)])
        mu, sd = A[tr].mean(0), A[tr].std(0); sd[sd == 0] = 1; A = (A - mu) / sd
        _, sv, V = np.linalg.svd(A[tr], full_matrices=False); V = V[sv > 1e-6 * sv[0]]; Z, Zt = A[tr] @ V.T, A[test] @ V.T
        for w in WEIGHTS:
            m = LogisticRegression(max_iter=4000, C=.05, class_weight="balanced").fit(Z, y[tr], sample_weight=np.r_[np.ones(len(lib)), np.full(len(own), float(w))]); P = m.predict_proba(Zt)
            named = np.isin(m.classes_, [s for s in pool if s not in unnamed])
            for b in BOOSTS:
                Q = P * np.where(named, b, 1.0); Q /= Q.sum(1, keepdims=True); order = (-Q).argsort(1)
                for i, o, q in zip(test, order, Q.max(1)):
                    out.append((k, w, b, int(i), bool(m.classes_[o[0]] == y[i]), bool(y[i] in m.classes_[o[:3]]), y[i] in unnamed, bool(q >= .7), bool(y[i] in known)))
    return out


def main():
    E, F, y, place, day = load(); ps = sorted(set(place))
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as p: rows = sum(p.map(job, [(q, d) for q in ps for d in range(DRAWS)], chunksize=2), [])
    acc = defaultdict(lambda: defaultdict(list))      # (k, w, b, what) -> recording -> hits
    for k, w, b, i, right, top3, un, sure, known in rows:
        acc[k, w, b, "right"][i].append(right); acc[k, w, b, "three"][i].append(top3)
        acc[k, w, b, "right, not named yet" if un else "right, named"][i].append(right); acc[k, w, b, "three, not named yet" if un else "three, named"][i].append(top3)
        if sure: acc[k, w, b, "right when 70% or more is shown"][i].append(right)
        acc[k, w, b, "shown 70% or more"][i].append(sure)
    val = {key: {i: float(np.mean(v)) for i, v in d.items()} for key, d in acc.items()}; ids = np.array(sorted({r[3] for r in rows})); pl = place[ids]; qs = sorted(set(pl)); knobs = [(w, b) for w in WEIGHTS for b in BOOSTS]
    mean3 = {kn: np.array([np.mean([val[k, *kn, "right"][i] for k in KS]) for i in ids]) for kn in knobs}
    pick = {q: max(knobs, key=lambda kn: mean3[kn][pl != q].mean()) for q in qs}; best = max(knobs, key=lambda kn: mean3[kn].mean()); rng = np.random.default_rng(22); where = {q: np.flatnonzero(pl == q) for q in qs}
    recs, places = [rng.integers(0, len(ids), len(ids)) for _ in range(2000)], [np.concatenate([where[qs[j]] for j in rng.integers(0, len(qs), len(qs))]) for _ in range(2000)]
    ci = lambda v, D: [round(float(np.percentile([np.nanmean(v[d]) for d in D], c)), 3) for c in (2.5, 97.5)]
    def of(what, k, kn_of): return np.array([val[k, *kn_of(q), what].get(i, np.nan) for i, q in zip(ids, pl)])
    out = {"places": len(qs), "recordings": len(ids), "species": len(set(y[ids])), "picked for each place": {f"weight {w}, named x{b}": sum(v == (w, b) for v in pick.values()) for w, b in sorted(set(pick.values()))}, "best over all places": best}
    d = np.array([mean3[pick[q]][n] - mean3[TODAY][n] for n, q in enumerate(pl)]); out["average gain over k = 1, 2, 3"] = {"points": round(float(d.mean()), 3), "over recordings": ci(d, recs), "over places": ci(d, places)}
    for k in KS:
        out[f"{k} named"] = {what: {"today": round(float(np.nanmean(a := of(what, k, lambda q: TODAY))), 3), "picked": round(float(np.nanmean(b := of(what, k, pick.get))), 3), "picked, over places": ci(b, places), "difference, over places": ci(b - a, places)}
                             for what in ("right", "three", "right, named", "right, not named yet", "three, not named yet", "right when 70% or more is shown", "shown 70% or more")}
    out["every pair, with hindsight (average over k)"] = {f"weight {w}, named x{b}": round(float(mean3[w, b].mean()), 3) for w, b in knobs}
    (B.ROOT / "results/trust_the_user.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf8"); print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
