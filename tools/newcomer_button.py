"""Test 23: named species first, and one button for a newcomer (rules: PROTOCOL_BETTER.md)

python tools/newcomer_button.py [processes]      -> results/newcomer_button.json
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
        m = LogisticRegression(max_iter=4000, C=.05, class_weight="balanced").fit(Z, y[tr], sample_weight=np.r_[np.ones(len(lib)), np.full(len(own), 3.0)]); P = m.predict_proba(Zt)
        named = np.isin(m.classes_, [s for s in pool if s not in unnamed])
        for b in (1, 3, 10, 30):
            Q = P * np.where(named, b, 1.0); Q /= Q.sum(1, keepdims=True); order = (-Q).argsort(1)
            for i, o, q in zip(test, order, Q.max(1)):
                fresh = next((c for c in o if not named[c]), None); two = list(o[:2]) + [fresh if fresh is not None and fresh not in o[:2] else o[2]]
                for layout, three in ((("plain", o[:3]),) if b == 1 else (("plain", o[:3]), ("newcomer", two))):
                    out.append((k, b, layout, int(i), bool(m.classes_[o[0]] == y[i]), bool(y[i] in m.classes_[three]), y[i] in unnamed, bool(q >= .7)))
    return out


def main():
    E, F, y, place, day = load(); ps = sorted(set(place))
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as p: rows = sum(p.map(job, [(q, d) for q in ps for d in range(DRAWS)], chunksize=2), [])
    acc = defaultdict(lambda: defaultdict(list))
    for k, b, lay, i, right, three, un, sure in rows:
        c = (b, lay); part = "not named yet" if un else "named"
        for what, v in (("right", right), ("three", three), (f"right, {part}", right), (f"three, {part}", three), ("shown 70% or more", sure)): acc[k, c, what][i].append(v)
        if sure: acc[k, c, "right when 70% or more is shown"][i].append(right)
    val = {key: {i: float(np.mean(v)) for i, v in d.items()} for key, d in acc.items()}; ids = np.array(sorted({r[3] for r in rows})); pl = place[ids]; qs = sorted(set(pl)); today = (1, "plain"); cand = sorted({(r[1], r[2]) for r in rows} - {today})
    mean3 = lambda c, what: np.array([np.nanmean([val[k, c, what].get(i, np.nan) for k in KS]) if any(i in val[k, c, what] for k in KS) else np.nan for i in ids])
    R, U = {c: mean3(c, "right") for c in cand + [today]}, {c: mean3(c, "three, not named yet") for c in cand + [today]}
    def choose(m):
        ok = [c for c in cand if np.nanmean(U[c][m]) >= np.nanmean(U[today][m]) - .05]; return max(ok, key=lambda c: R[c][m].mean()) if ok else today
    pick = {q: choose(pl != q) for q in qs}; best = choose(np.ones(len(ids), bool)); rng = np.random.default_rng(23); where = {q: np.flatnonzero(pl == q) for q in qs}
    places = [np.concatenate([where[qs[j]] for j in rng.integers(0, len(qs), len(qs))]) for _ in range(2000)]; ci = lambda v: [round(float(np.percentile([np.nanmean(v[d]) for d in places], c)), 3) for c in (2.5, 97.5)]
    got = lambda T: np.array([T[pick[q]][n] for n, q in enumerate(pl)]); name = lambda c: f"named x{c[0]}, {c[1]} buttons"
    out = {"places": len(qs), "recordings": len(ids), "picked for each place": {name(c): sum(v == c for v in pick.values()) for c in sorted(set(pick.values()))}, "best over all places": name(best),
           "average gain, right first suggestion": [round(float((got(R) - R[today]).mean()), 3), ci(got(R) - R[today])], "average change, species not named yet among the three": [round(float(np.nanmean(got(U) - U[today])), 3), ci(got(U) - U[today])]}
    for k in KS:
        out[f"{k} named"] = {}
        for what in ("right", "three", "right, named", "three, named", "right, not named yet", "three, not named yet", "right when 70% or more is shown", "shown 70% or more"):
            a = np.array([val[k, today, what].get(i, np.nan) for i in ids]); b = np.array([val[k, pick[q], what].get(i, np.nan) for i, q in zip(ids, pl)]); out[f"{k} named"][what] = {"today": round(float(np.nanmean(a)), 3), "picked": round(float(np.nanmean(b)), 3), "difference, over places": ci(b - a)}
    out["every candidate, with hindsight"] = {name(c): {"right": round(float(R[c].mean()), 3), "not named yet, among the three": round(float(np.nanmean(U[c])), 3)} for c in [today] + cand}
    (B.ROOT / "results/newcomer_button.json").write_text(json.dumps(out, indent=1), encoding="utf8"); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
