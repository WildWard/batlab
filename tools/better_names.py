"""Test 19, step 2: can the species be named better at a new place? (rules: PROTOCOL_BETTER.md)

python tools/better_names.py      -> results/better_names.json
The winner is chosen inside every training fold, never on the places it is then tested on.
"""
import glob, json, os, sys, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
D, W = ROOT / "data/dataset/SEA_full", ROOT / "data/windows"
sys.path[:0] = [str(ROOT / "tools")]
INPUTS, TAKES, KINDS = ("plain12", "clean12", "clean24"), ("M", "S", "MS"), ("listen", "places", "lda", "frequency")
CAND = [(i, t, k) for i in ("plain12", "clean12", "clean24", "clean12+24") for t in TAKES for k in KINDS]      # CAND[0] is Listen as it is


def data():
    from retest_sites import km
    z = np.load(W / "SEA_full_recordings.npz"); uid = z["uid"]
    man = {m["uid"]: m for m in json.loads((D / "manifest.json").read_text(encoding="utf8"))}
    raw = {r["chirovox"]: r for f in glob.glob(str(ROOT / "raw/*.json")) for r in json.load(open(f, encoding="utf8"))}
    y, name = np.array([man[u]["taxon"] for u in uid]), np.array([man[u]["locality"] for u in uid])
    pos = [(float(raw[u]["latitude"]), float(raw[u]["longitude"])) for u in uid]
    place = {n: n for n in set(name)}
    def root(n):
        while place[n] != n: n = place[n]
        return n
    pts = sorted({(n, p) for n, p in zip(name, pos)})
    for i, (n, p) in enumerate(pts):
        for m, q in pts[:i]:
            if km(p, q) <= 5: place[root(n)] = root(m)
    first = {}
    for n in sorted(set(name)): first.setdefault(root(n), n)      # a fixed name for every place, so the folds are the same on every run
    merged = np.array([first[root(n)] for n in name])
    m = np.load(W / "SEA_full_measured.npz"); assert (m["uid"] == uid).all()
    X = {"plain12": {"M": z["E"]}}
    for k in INPUTS:
        q = np.load(W / f"inputs_{k}.npz"); at = {u: n for n, u in enumerate(q["uid"])}; X.setdefault(k, {})
        for t in "MS":
            means = np.stack([q[t][q["rec"] == at[u]].mean(0) if (q["rec"] == at[u]).any() else np.full(q[t].shape[1], np.nan) for u in uid])
            bad = np.isnan(means[:, 0]); means[bad] = np.nanmean(means, 0); X[k][t] = means
        X[k]["MS"] = np.hstack([X[k]["M"], X[k]["S"]])
    return X, m["F"].astype(float), y, merged, uid


def split(groups, seed, k):
    g = {v: i for i, v in enumerate(np.random.default_rng(seed).permutation(sorted(set(groups))))}
    f = np.array([g[v] % k for v in groups])
    return [(np.flatnonzero(f != j), np.flatnonzero(f == j)) for j in range(k)]


def frequency_logp(F, y, tr, te, cls):
    """How likely is the measured frequency (and having a constant tone) for each species? Learned from the training recordings."""
    ok = np.isfinite(F[:, 0]); f, cf = np.log(np.where(ok, F[:, 0], 1.0)), F[:, -1] == 1; out = np.zeros((len(te), len(cls)))
    dev = {c: [] for c in (True, False)}; loc = {}
    for j, s in enumerate(cls):
        for c in (True, False):
            v = f[[i for i in tr if y[i] == s and ok[i] and cf[i] == c]]
            if len(v): loc[j, c] = np.median(v)
            if len(v) > 1: dev[c] += list(np.abs(v - np.median(v)))
    scale = {c: max(1.4826 * float(np.median(dev[c])) if dev[c] else 0.1, 0.01) for c in dev}
    for a, i in enumerate(te):
        if not ok[i]: continue
        for j, s in enumerate(cls):
            own = [k for k in tr if y[k] == s and ok[k]]; share = (sum(cf[k] == cf[i] for k in own) + .5) / (len(own) + 1)
            d = 1 / 3.0 if (j, bool(cf[i])) not in loc else (lambda t, sc: .3676 / sc * (1 + t * t / 3) ** -2)((f[i] - loc[j, bool(cf[i])]) / scale[bool(cf[i])], scale[bool(cf[i])])   # Student t, 3 degrees of freedom
            out[a, j] = np.log(share) + np.log(.95 * d + .05 / 3.0)
    return out


def fit_all(X, F, y, place, tr, te, takes=TAKES, inputs=INPUTS):
    """log scores of every candidate for te, trained on tr"""
    from sklearn.covariance import ledoit_wolf
    from sklearn.linear_model import LogisticRegression
    cls = np.array(sorted(set(y[tr]))); L = {}; fl = None
    med = np.nanmedian(F[tr], 0); FF = np.where(np.isfinite(F), F, med)
    for i in inputs:
        for t in takes:
            A = np.hstack([X[i][t], np.repeat(FF, 3, axis=1)]); mu, sd = A[tr].mean(0), A[tr].std(0); sd[sd == 0] = 1; A = (A - mu) / sd
            _, s, V = np.linalg.svd(A[tr], full_matrices=False); V = V[s > 1e-6 * s[0]]; Ztr, Zte = A[tr] @ V.T, A[te] @ V.T      # a rotation: the same result, faster
            lr = lambda a, b: (lambda m: m.predict_log_proba(b))(LogisticRegression(max_iter=4000, C=.05, class_weight="balanced").fit(a, y[tr]))
            base = lr(Ztr, Zte); L[i, t, "listen"] = base
            if fl is None: fl = frequency_logp(F, y, tr, te, cls)
            L[i, t, "frequency"] = base + fl
            # the directions in which one species differs between places
            diff, within = [], []
            for c in cls:
                ix = np.flatnonzero(y[tr] == c); ps = sorted(set(place[tr][ix])); means = [Ztr[ix[place[tr][ix] == p]].mean(0) for p in ps]
                within += [Ztr[ix[place[tr][ix] == p]] - m for p, m in zip(ps, means)]
                if len(ps) > 1: diff += [(m - np.mean(means, 0)) * np.sqrt(len(ps) / (len(ps) - 1)) for m in means]
            wi = np.vstack(within); sigma2 = (wi ** 2).sum() / max(1, len(wi) - len(within)) / Ztr.shape[1]
            _, ds, dV = np.linalg.svd(np.array(diff) / np.sqrt(max(1, len(diff))), full_matrices=False); shrink = 1 / np.sqrt(1 + ds ** 2 / sigma2) - 1
            fix = lambda Z: Z + (Z @ dV.T * shrink) @ dV
            L[i, t, "places"] = lr(fix(Ztr), fix(Zte))
            m = np.array([Ztr[y[tr] == c].mean(0) for c in cls]); R = Ztr - m[np.searchsorted(cls, y[tr])]
            P = np.linalg.inv(ledoit_wolf(R, assume_centered=True)[0]); g = Zte @ P @ m.T - .5 * np.einsum("ij,jk,ik->i", m, P, m)
            L[i, t, "lda"] = g - np.logaddexp.reduce(g, 1, keepdims=True)
    for t in takes:
        if "clean12" in inputs and "clean24" in inputs:
            for k in KINDS: L["clean12+24", t, k] = (L["clean12", t, k] + L["clean24", t, k]) / 2
    return cls, L


def job(a):
    warnings.filterwarnings("ignore")
    seed, fold = a; X, F, y, place, _ = job.data if hasattr(job, "data") else setattr(job, "data", data()) or job.data
    tr, te = split(place, seed, 5)[fold]; te = te[np.isin(y[te], y[tr])]
    inner = Counter(); n = 0
    for itr, ite in split(place[tr], 100 + seed, 4):
        itr, ite = tr[itr], tr[ite]; ite = ite[np.isin(y[ite], y[itr])]
        if not len(ite): continue
        cls, L = fit_all(X, F, y, place, itr, ite); n += len(ite)
        for c, l in L.items(): inner[c] += int((cls[l.argmax(1)] == y[ite]).sum())
    best = max(CAND, key=lambda c: inner[c])      # ties: the first in the list, and Listen as it is comes first
    cls, L = fit_all(X, F, y, place, tr, te)
    conf = {}
    for c in {CAND[0], best}:
        l = L[c] - np.logaddexp.reduce(L[c], 1, keepdims=True); conf[c] = np.exp(l.max(1))
    top3 = {c: np.array([t in cls[r] for t, r in zip(y[te], (-L[c]).argsort(1)[:, :3])]) for c in {CAND[0], best}}
    print(seed, fold, "picked", best, "inner", round(inner[best] / n, 3), "Listen inner", round(inner[CAND[0]] / n, 3), flush=True)
    return te, best, {c: cls[l.argmax(1)] for c, l in L.items()}, conf, top3


def main():
    X, F, y, place, uid = data()
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as p: res = p.map(job, [(s, f) for s in range(5) for f in range(5)], chunksize=1)
    hit = {c: [np.zeros((len(y), 2)), np.zeros(len(y))] for c in CAND + ["picked"]}; sure = {k: [] for k in ("Listen", "picked")}
    three = {k: [np.zeros(len(y)), np.zeros(len(y))] for k in ("Listen", "picked")}
    for te, best, G, conf, top3 in res:
        for k, c in (("Listen", CAND[0]), ("picked", best)): three[k][0][te] += top3[c]; three[k][1][te] += 1
        for c in CAND + ["picked"]:
            g = G[best if c == "picked" else c]; ok = np.c_[g == y[te], [a.split()[0] == b.split()[0] for a, b in zip(g, y[te])]]
            hit[c][0][te] += ok; hit[c][1][te] += 1
        for k, c in (("Listen", CAND[0]), ("picked", best)): sure[k] += [(q, a == b) for q, a, b in zip(conf[c], G[c], y[te])]
    use = hit["picked"][1] > 0; rate = {c: h[0][use] / h[1][use, None] for c, h in hit.items()}; pl = place[use]; rng = np.random.default_rng(19)
    ps = sorted(set(pl)); where = {p: np.flatnonzero(pl == p) for p in ps}
    rec_draws = [rng.integers(0, use.sum(), use.sum()) for _ in range(2000)]; place_draws = [np.concatenate([where[ps[j]] for j in rng.integers(0, len(ps), len(ps))]) for _ in range(2000)]
    ci = lambda v, draws: [round(float(np.percentile([v[d].mean() for d in draws], q)), 3) for q in (2.5, 97.5)]
    def row(r): return {"species": round(float(r[:, 0].mean()), 3), "over recordings": ci(r[:, 0], rec_draws), "over places": ci(r[:, 0], place_draws), "genus": round(float(r[:, 1].mean()), 3), "genus over recordings": ci(r[:, 1], rec_draws)}
    diff = rate["picked"] - rate[CAND[0]]
    out = {"recordings": int(use.sum()), "places": len(ps), "Listen as it is": row(rate[CAND[0]]), "picked inside the training folds": row(rate["picked"]), "difference": row(diff),
           "right species among the first three": {k: round(float((a[use] / b[use]).mean()), 3) for k, (a, b) in three.items()},
           "picked how often": {" / ".join(c): n for c, n in Counter(r[1] for r in res).most_common()},
           "with hindsight": dict(sorted(((" / ".join(c), round(float(rate[c][:, 0].mean()), 3)) for c in CAND), key=lambda t: -t[1]))}
    for k, v in sure.items():
        v.sort(key=lambda t: -t[0]); out[f"answering only the surest, {k}"] = {f"{int(100 * s)}%": {"right": round(float(np.mean([o for _, o in v[:int(s * len(v))]])), 3), "from": round(float(v[int(s * len(v)) - 1][0]), 2)} for s in (.2, .3, .4, .5, .75, 1)}
    (ROOT / "results/better_names.json").write_text(json.dumps(out, indent=1), encoding="utf8"); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
