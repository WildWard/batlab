"""Test 33: does Listen tell bats from noise better with the clearness of the calls and with what is heard around them? (rules: PROTOCOL_BAT_OR_NOT.md)

python tools/bat_or_not_more.py      results/bat_or_not_more.json and the screen, about a minute or two
"""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import json, sys, time, warnings
from multiprocessing import Pool
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(HERE / "tools")]
import jambi_test as J
RUNS, RECIPES = 20, {"as it is": ((), 3), **{f"{'+'.join(b)}, {w} times": (b, w) for b in (("clear",), ("around",), ("clear", "around")) for w in (3, 30)}}


def load(pl):
    from listen import calls
    z = np.load(J.J / "bat_or_not.npz"); rows = [(n, *r) for n, r in enumerate(json.loads(str(z["rows"]))) if J.place(r[0]) == pl]; T, R = J.tags(), J.recs(); ix, y, clear, around = [], [], [], []
    for f in sorted({r[1] for r in rows}):
        P = R[f]["passes"]; t = np.array([(p[0] + p[1]) / 2 for p in P]); fc = np.array([(p[4] or {}).get("f_char_khz", np.nan) or np.nan for p in P], float); ok = np.array([calls.sound_type(p[4])["type"] != "unclear" for p in P])
        minutes = max(1, int(np.ceil(R[f]["seconds"] / 60)))
        for n, g, i, k in rows:
            if g != f: continue
            p = P[i]; s = p[4] or {}; over = [x for x in T.get(f, []) if min(p[1], x["b"]) > max(p[0], x["a"])]
            if k and not any(J.is_bat(x) and J.in_box(p, x) for x in over): continue
            near = np.abs(t - t[i]) <= 60; near[i] = False; own = fc[i] if np.isfinite(fc[i]) else p[2]; same = lambda w: np.abs(fc - own) <= w
            ix.append(n); y.append(k); clear.append([np.log1p(s.get("n_calls") or 0), s.get("snr_db") or p[3], np.log1p(s.get("interval_ms") or 0), float(ok[i])])
            around.append([np.log1p(near.sum()), np.log1p((near & ok & same(3)).sum()), same(2).mean(), len(set((t[same(2)] // 60).astype(int))) / minutes])
    return z["E"][ix], z["F"][ix], np.array(y), {"clear": np.array(clear, float), "around": np.array(around, float)}


def table(d, recipe):
    (E, F, _, B), (blocks, w) = d, RECIPES[recipe]; return np.hstack([E, np.repeat(F, 3, axis=1)] + [np.repeat(B[b], w, axis=1) for b in blocks])


def one(job):
    from sklearn.metrics import roc_auc_score
    warnings.filterwarnings("ignore"); pl, recipe, r = job; d = load.d[pl] if hasattr(load, "d") and pl in load.d else None
    if d is None: load.d = getattr(load, "d", {}); d = load.d[pl] = load(pl)
    X, y = table(d, recipe), d[2]; o = np.random.default_rng([33, ("BP1", "BP2", "BP3").index(pl), r]).permutation(len(y)); out = {}
    for n in (25, 100, 200):
        k = n
        while min((y[o[:k]] == c).sum() for c in (0, 1)) < 3: k += 1
        q = J.model().fit(X[o[:k]], y[o[:k]]).predict_proba(X[o[k:]])[:, 1]; t = y[o[k:]]; out[n] = [float((q[t == 1] < .5).mean()), float((q[t == 0] >= .5).mean()), float(roc_auc_score(t, q))]
    return pl, recipe, out


def run(pool, sites, recipes):
    got = {}
    for pl, rc, o in pool.imap_unordered(one, [(p, c, r) for p in sites for c in recipes for r in range(RUNS)], chunksize=5): got.setdefault(pl, {}).setdefault(rc, []).append(o)
    return {pl: {rc: {n: dict(zip(("bats lost", "others kept", "AUC"), np.round(np.mean([x[n] for x in v], 0), 3).tolist())) for n in (25, 100, 200)} for rc, v in g.items()} for pl, g in got.items()}


if __name__ == "__main__":
    t = time.time(); err = lambda s, n: (s[n]["bats lost"] + s[n]["others kept"]) / 2
    with Pool(5) as pool:
        dev = run(pool, ["BP1"], list(RECIPES))["BP1"]; best = max((r for r in RECIPES if r != "as it is"), key=lambda r: dev[r][100]["AUC"])
        conf = run(pool, ["BP2", "BP3"], ["as it is", best])
    out = {"development, BP1": dev, "chosen": best, "confirmation": conf, "error, points less": {pl: {n: round(100 * (err(s["as it is"], n) - err(s[best], n)), 1) for n in (25, 100, 200)} for pl, s in conf.items()}}
    out["yes"] = all(v[100] >= 2 and v[25] >= -.5 for v in out["error, points less"].values()); out["seconds"] = round(time.time() - t)
    (HERE / "results/bat_or_not_more.json").write_text(json.dumps(out, indent=1), encoding="utf8"); print(json.dumps(out, indent=1))
