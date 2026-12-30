"""Test 24: Listen's classifier times a frequency rule, in three situations (rules: PROTOCOL_BETTER.md)

python tools/both_together.py measure      the calls of the chosen Jambi passes and of the library, measured by the present Listen
python tools/both_together.py score [n]    results/both_together.json
"""
import json, os, sys, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
from collections import defaultdict
from multiprocessing import Pool
import numpy as np
import better_names as B
import jambi_test as J
from name_a_few import load
FJ, FL = J.J / "chosen_measured_again.npz", B.W / "SEA_full_measured_no_echo.npz"


def measure_file(a):
    from listen import calls, detect
    f, ps = a; rec = detect.Recording(J.J / "audio" / f); out = []
    for n, p in ps:
        o = max(0.0, p[0] - .6); ar = rec.segment(o, p[1] + .6); c = ar[int((p[0] - o) * detect.SR): int((p[1] - o) * detect.SR)]
        out.append((n, calls.feature_vector(calls.summarise(calls.measure_calls(c, rec.real_sr, ar)))))
    return out


def measure_library(a):
    from listen import calls
    from prepare_windows import load as read
    n, f, khz = a; return n, calls.feature_vector(calls.summarise(calls.measure_calls(read(B.D / f, khz))) or {})


def measure(n):
    rows = json.loads(str(np.load(J.J / "chosen.npz")["rows"])); R = J.recs(); by = defaultdict(list)
    for i, r in enumerate(rows): by[r["f"]].append((i, R[r["f"]]["passes"][r["i"]]))
    man = {m["uid"]: m for m in json.loads((B.D / "manifest.json").read_text(encoding="utf8"))}; uid = np.load(B.W / "SEA_full_recordings.npz")["uid"]
    with Pool(n) as p:
        F = np.full((len(rows), 7), np.nan)
        for part in p.imap_unordered(measure_file, by.items()):
            for i, v in part: F[i] = v
        np.savez_compressed(FJ, F=F); print("Jambi", len(F), flush=True)
        G = np.full((len(uid), 7), np.nan)
        for i, v in p.imap_unordered(measure_library, [(i, man[u]["file"], man[u].get("samplerate_khz", "")) for i, u in enumerate(uid)]): G[i] = v
        np.savez_compressed(FL, F=G, uid=uid); print("library", len(G), flush=True)


def fit(E, F, y, tr, te, w=None):
    """classes, log scores of Listen today, log scores of both together"""
    from sklearn.linear_model import LogisticRegression
    cls = np.array(sorted(set(y[tr]))); med = np.nanmedian(F[tr], 0); med = np.where(np.isfinite(med), med, 0); A = np.hstack([E, np.repeat(np.where(np.isfinite(F), F, med), 3, axis=1)])
    mu, sd = A[tr].mean(0), A[tr].std(0); sd[sd == 0] = 1; A, Z = (A[te] - mu) / sd, (A[tr] - mu) / sd; _, s, V = np.linalg.svd(Z, full_matrices=False); V = V[s > 1e-6 * s[0]]
    m = LogisticRegression(max_iter=4000, C=.05, class_weight="balanced").fit(Z @ V.T, y[tr], sample_weight=w); L = m.predict_log_proba(A @ V.T)
    return cls, L, L + B.frequency_logp(F, y, tr, te, cls)


def job(a):
    warnings.filterwarnings("ignore"); what, p, draw = a; d = job.d if hasattr(job, "d") else setattr(job, "d", {}) or job.d
    if what == "A":
        if "A" not in d:
            z = np.load(J.J / "chosen.npz"); rows = json.loads(str(z["rows"])); y = np.array([next((s.split(":")[1] for s in r.get("sets", []) if s.startswith("time:")), "") for r in rows])
            d["A"] = z["E"], np.load(FJ)["F"], y, np.array([r["f"] for r in rows]), np.array([r["place"] for r in rows]), z["F"].astype(float)
        from sklearn.neighbors import KNeighborsClassifier
        E, F, y, fr, pl, old = d["A"]; k, seed = draw; PL = ("BP1", "BP2", "BP3"); cls = ["B", "C", "P. stenopterus", "insect", "R. sedulus"]; te = np.flatnonzero((pl == p) & (y != "")); here = [c for c in cls if (y[te] == c).any()]; te = te[np.isin(y[te], here)]
        r2 = np.random.default_rng([k, PL.index(p)])
        for _ in range(seed + 1): tr = sum((J.spread(np.flatnonzero((pl != p) & (y == c)), fr, k, r2) for c in cls if ((pl != p) & (y == c)).any()), [])
        tr = np.array(tr); c, L, Q = fit(E, F, y, tr, te); _, O, _ = fit(E, old, y, tr, te); lf = lambda ix: np.log(np.where(np.isfinite(F[ix, :1]), F[ix, :1], np.nanmedian(F[tr, 0])))
        kn = KNeighborsClassifier(min(5, len(tr))).fit(lf(tr), y[tr]).predict(lf(te)); bal = lambda g: float(np.mean([(g[y[te] == q] == q).mean() for q in here]))
        return what, k, p, {"Listen today": bal(c[L.argmax(1)]), "both together": bal(c[Q.argmax(1)]), "Listen today, old measuring": bal(c[O.argmax(1)]), "frequency alone, nearest neighbours": bal(kn)}
    if "L" not in d: E, _, y, place, day = load(); d["L"] = E, np.load(FL)["F"].astype(float), y, place
    E, F, y, place = d["L"]
    if what == "B":
        rng = np.random.default_rng([21, sorted(set(place)).index(p), draw]); h = np.flatnonzero(place == p); lib = np.flatnonzero(place != p); pool, test = {}, []
        for s in sorted(set(y[h])):
            ix = rng.permutation(h[y[h] == s])
            if len(ix) >= 4: pool[s] = ix[:3]; test += ix[3:].tolist()
        if not pool: return None
        test, res = np.array(test), {}
        for k in (0, 1, 2, 3):
            own = np.array([i for v in pool.values() for i in v[:k]], int); c, L, Q = fit(E, F, y, np.r_[lib, own], test, np.r_[np.ones(len(lib)), np.full(len(own), 3.0)])
            res[k] = {n: ([bool(c[a] == t) for a, t in zip(S.argmax(1), y[test])], [bool(t in c[o]) for o, t in zip((-S).argsort(1)[:, :3], y[test])]) for n, S in (("Listen today", L), ("both together", Q))}
        return what, None, p, (test.tolist(), res)
    tr, te = B.split(place, p, 5)[draw]; te = te[np.isin(y[te], y[tr])]; c, L, Q = fit(E, F, y, tr, te)
    return what, None, p, (te.tolist(), {n: [[bool(c[a] == t), c[a].split()[0] == t.split()[0], bool(t in c[o])] for a, o, t in zip(S.argmax(1), (-S).argsort(1)[:, :3], y[te])] for n, S in (("Listen today", L), ("both together", Q))})


def main(n):
    _, _, y, place, _ = load(); ps = sorted(set(place)); jobs = [("A", p, (k, s)) for k in (1, 2, 5, 10, 20, 40) for p in ("BP1", "BP2", "BP3") for s in range(20)] + [("B", p, d) for p in ps for d in range(10)] + [("C", s, f) for s in range(5) for f in range(5)]
    with Pool(n) as p: res = [r for r in p.imap_unordered(job, jobs, chunksize=2) if r]
    out = {"A": {}, "B": {}, "C": {}}; rng = np.random.default_rng(24)
    for k in (1, 2, 5, 10, 20, 40):
        rows = [r for r in res if r[0] == "A" and r[1] == k]; out["A"][f"{k} labels"] = {m: {"mean": round(float(np.mean([np.mean([r[3][m] for r in rows if r[2] == p]) for p in ("BP1", "BP2", "BP3")])), 3), **{p: round(float(np.mean([r[3][m] for r in rows if r[2] == p])), 3) for p in ("BP1", "BP2", "BP3")}} for m in rows[0][3]}
    def table(acc):      # name -> recording -> list of hits
        ids = np.array(sorted(next(iter(acc.values())))); v = {m: np.array([np.mean(a[i], 0) for i in ids]) for m, a in acc.items()}; pl = place[ids]; q = sorted(set(pl)); w = {a: np.flatnonzero(pl == a) for a in q}
        draws = [np.concatenate([w[q[j]] for j in rng.integers(0, len(q), len(q))]) for _ in range(2000)]; d = v["both together"][:, 0] - v["Listen today"][:, 0]
        return {**{m: [round(float(x), 3) for x in a.mean(0)] for m, a in v.items()}, "difference": round(float(d.mean()), 3), "over places": [round(float(np.percentile([d[x].mean() for x in draws], c)), 3) for c in (2.5, 97.5)], "recordings": len(ids)}
    for k in (0, 1, 2, 3):
        acc = {m: defaultdict(list) for m in ("Listen today", "both together")}
        for r in res:
            if r[0] == "B":
                for m in acc:
                    for i, a, b in zip(r[3][0], *r[3][1][k][m]): acc[m][i].append((a, b))
        out["B"][f"{k} named (right, among the first three)"] = table(acc)
    acc = {m: defaultdict(list) for m in ("Listen today", "both together")}
    for r in res:
        if r[0] == "C":
            for m in acc:
                for i, h in zip(r[3][0], r[3][1][m]): acc[m][i].append(h)
    out["C"] = {"new place, no label (right, right genus, among the first three)": table(acc)}
    (B.ROOT / "results/both_together.json").write_text(json.dumps(out, indent=1), encoding="utf8"); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    measure(n) if sys.argv[1] == "measure" else main(n)
