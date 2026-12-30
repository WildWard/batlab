"""Test 17, part 3 (bat or not), once more with rivals that get a fair chance, like tools/jambi_rivals.py does for part 2. Same passes, same draws.
python tools/jambi_rivals_bat.py      -> results/jambi_rivals_bat.json
"""
import json, warnings
from collections import defaultdict
import numpy as np
import jambi_test as J


def main():
    warnings.filterwarnings("ignore")
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    z = np.load(J.J / "chosen.npz"); rows = json.loads(str(z["rows"])); E = z["E"]; again = J.J / "chosen_measured_again.npz"
    F = (np.load(again)["F"] if again.exists() else z["F"]).astype(float); L = F.copy(); L[:, :5] = np.log(np.clip(L[:, :5], .1, None)); L = np.hstack([L, ~np.isfinite(F[:, :1])])      # "could not be measured" is a hint too
    fr, pl = np.array([r["f"] for r in rows]), np.array([r["place"] for r in rows]); PL = ("BP1", "BP2", "BP3")
    b = np.array([next((int(s[4:]) for s in r.get("sets", []) if s.startswith("bat:")), -1) for r in rows]); imp, sc = lambda: SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler
    ways = {"Listen": (np.hstack([E, np.repeat(F, 3, axis=1)]), J.model)}
    for name, M in (("pitch", L[:, [0, -1]]), ("all measurements", L)):
        ways |= {f"{name}, nearest neighbours": (M, lambda: make_pipeline(imp(), sc(), KNeighborsClassifier(5, weights="distance"))), f"{name}, bell curves": (M, lambda: make_pipeline(imp(), sc(), GaussianNB(var_smoothing=1e-2))),
                 f"{name}, free regression": (M, lambda: make_pipeline(imp(), sc(), LogisticRegression(C=10, max_iter=4000))), f"{name}, forest": (M, lambda: make_pipeline(imp(), RandomForestClassifier(200, random_state=0, n_jobs=2)))}
    out = {}
    for n in (10, 25, 50, 100):
        acc = {m: defaultdict(list) for m in ways}
        for p in PL:
            te = np.flatnonzero((pl == p) & (b >= 0)); r2 = np.random.default_rng([n, 9, PL.index(p)])
            for _ in range(20):
                tr = J.spread(np.flatnonzero((pl != p) & (b == 1)), fr, n // 2, r2) + J.spread(np.flatnonzero((pl != p) & (b == 0)), fr, n - n // 2, r2)
                for m, (M, make) in ways.items(): acc[m][p].append(roc_auc_score(b[te], make().fit(M[tr], b[tr]).predict_proba(M[te])[:, 1]))
        out[f"{n} answers"] = dict(sorted(((m, {"mean": round(float(np.mean([np.mean(v) for v in d.values()])), 3), **{p: round(float(np.mean(d[p])), 3) for p in PL}}) for m, d in acc.items()), key=lambda t: -t[1]["mean"]))
    (J.HERE / "results/jambi_rivals_bat.json").write_text(json.dumps(out, indent=1), encoding="utf8")
    for k, v in out.items(): print(k, {m: x["mean"] for m, x in v.items()})


if __name__ == "__main__":
    main()
