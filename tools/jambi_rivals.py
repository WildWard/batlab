"""Test 17, a check made after its scores were read: were the simple rivals too weak, and how hard is "found"?

The rules asked for "call frequency alone, the simple rule a person would use". The script gave the frequency to the same heavily restrained classifier Listen uses, which cannot
bend one number into five classes. So here the rivals get four other chances each, and the best one counts. Same passes, same draws as Test 17 (matched by time).
python tools/jambi_rivals.py           -> results/jambi_rivals.json
python tools/jambi_rivals.py freq      the second version the rules ask for (a pass must match its mark in time and in pitch), 10 labels per kind, added to the same file
"""
import json, sys, warnings
import numpy as np
import jambi_test as J
from collections import defaultdict


def main(kind="time:", labels=(5, 10, 40)):
    warnings.filterwarnings("ignore")
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    T, R = J.tags(), J.recs(); out = {}; file = J.HERE / "results/jambi_rivals.json"
    covered = total = 0.0; tag_hit = tag_n = 0; rng = np.random.default_rng(171)
    for f, r in R.items() if kind == "time:" else ():      # how much of the evening lies inside passes, and how often a mark put down at random would count as found
        iv = sorted((p[0], p[1], p[2], (p[4] or {}).get("f_char_khz")) for p in r["passes"]); end = 0.0; total += r["seconds"]
        for a, b, *_ in iv: covered += max(0, b - max(a, end)); end = max(end, b)
        ts = [t for t in T.get(f, []) if J.is_bat(t) and t["sure"] and t["b"] - t["a"] >= .3]
        for t in ts:
            for _ in range(20):
                a = rng.uniform(0, max(0.01, r["seconds"] - (t["b"] - t["a"]))); b = a + t["b"] - t["a"]; tag_n += 1
                tag_hit += any(min(q, b) > max(p, a) and any(x is not None and t["lo"] - J.MARGIN <= x <= t["hi"] + J.MARGIN for x in (pk, fc)) for p, q, pk, fc in iv)
    if kind == "time:": out["share of the evening inside passes"] = round(covered / total, 3); out["a mark put down at random would count as found, right frequency"] = round(tag_hit / tag_n, 3)
    z = np.load(J.J / "chosen.npz"); rows = json.loads(str(z["rows"])); E, F = z["E"], z["F"].astype(float); L = np.where(np.isfinite(F), F, np.nan); L[:, :5] = np.log(np.clip(L[:, :5], .1, None))
    fr, pl = np.array([r["f"] for r in rows]), np.array([r["place"] for r in rows]); PL = ("BP1", "BP2", "BP3")
    y = np.array([next((s.split(":")[1] for s in r.get("sets", []) if s.startswith(kind)), "") for r in rows]); cls = ["B", "C", "P. stenopterus", "insect", "R. sedulus"]
    imp, sc = lambda: SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler
    ways = {"Listen": (np.hstack([E, np.repeat(F, 3, axis=1)]), J.model)}
    for name, M in (("frequency", L[:, :1]), ("measurements", L)):
        ways |= {f"{name}, nearest class centre": (M, lambda: make_pipeline(imp(), sc(), NearestCentroid())), f"{name}, bell curves": (M, lambda: make_pipeline(imp(), sc(), GaussianNB(var_smoothing=1e-2))),
                 f"{name}, nearest neighbours": (M, lambda: make_pipeline(imp(), sc(), KNeighborsClassifier(5))), f"{name}, free regression": (M, lambda: make_pipeline(imp(), sc(), LogisticRegression(C=10, max_iter=4000, class_weight="balanced"))),
                 f"{name}, forest": (M, lambda: make_pipeline(imp(), RandomForestClassifier(200, class_weight="balanced", random_state=0, n_jobs=2)))}
    for k in labels:
        acc = {m: defaultdict(list) for m in ways}
        for p in PL:
            te = np.flatnonzero((pl == p) & (y != "")); r2 = np.random.default_rng([k, PL.index(p)]); here = [c for c in cls if (y[te] == c).any()]; te = te[np.isin(y[te], here)]
            for _ in range(20):
                tr = sum((J.spread(np.flatnonzero((pl != p) & (y == c)), fr, k, r2) for c in cls if ((pl != p) & (y == c)).any()), [])
                for m, (M, make) in ways.items():
                    g = make().fit(M[tr], y[tr]).predict(M[te]); acc[m][p].append(np.mean([(g[y[te] == c] == c).mean() for c in here]))
        out[f"k={k}" if kind == "time:" else f"matched by time and pitch, k={k}"] = dict(sorted(((m, {"mean": round(float(np.mean([np.mean(v) for v in d.values()])), 3), **{p: round(float(np.mean(d[p])), 3) for p in PL}}) for m, d in acc.items()), key=lambda t: -t[1]["mean"]))
    file.write_text(json.dumps(out if kind == "time:" else json.loads(file.read_text(encoding="utf8")) | out, indent=1), encoding="utf8"); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main("freq:", (10,)) if "freq" in sys.argv else main()
