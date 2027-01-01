"""Test 32: finding the bats in the pile "not a bat" (rules: PROTOCOL_BAT_OR_NOT.md). Needs data/jambi/bat_or_not.npz from tools/is_it_a_bat.py.

python tools/second_look.py      results/second_look.json and the screen, about a minute
"""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import json, sys, time, warnings
from multiprocessing import Pool
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(HERE / "tools")]
import junk_pages as P
RUNS, FIRST, ROUND = 20, 25, 15


def one(job):
    warnings.filterwarnings("ignore")
    pl, r = job; E, F, y = P.site(pl); X = np.hstack([E, np.repeat(F, 3, axis=1)]); rng = np.random.default_rng([32, P.PL.index(pl), r]); out = {}
    # A: 100 random answers, then the pile from the most bat-like pass down
    order = rng.permutation(len(y)); ix, rest = order[:100], order[100:]; p = P.chance(X, y, ix, rest); pile = rest[p < .5]; pile = pile[np.argsort(-p[p < .5], kind="stable")]; b = y[pile] == 1
    out["A"] = {"pile": len(pile), "bats in it": int(b.sum()), "share of all unanswered bats": float(b.sum() / (y[rest] == 1).sum()),
                **{f"first {k}": float(b[:round(len(pile) * f)].sum() / b.sum()) for k, f in (("tenth", .1), ("quarter", .25), ("half", .5))}}
    # B: half of the site is the test, the answers come from the other half
    order = rng.permutation(len(y)); test, pool = order[:len(y) // 2], order[len(y) // 2:]; start = pool[P.first(y[pool], rng)]; out["B"] = {}
    for how in ("random", "least sure"):
        said, left = list(start), np.setdiff1d(pool, start)
        for goal in (100, 200):
            while len(said) < goal:
                n = min(ROUND, goal - len(said)); new = rng.permutation(left)[:n] if how == "random" else left[np.argsort(np.abs(P.chance(X, y, np.array(said), left) - .5), kind="stable")[:n]]
                said += list(new); left = np.setdiff1d(left, new)
            q = P.chance(X, y, np.array(said), test); t = y[test]; out["B"][f"{how}, {goal}"] = [float((q[t == 1] < .5).mean()), float((q[t == 0] >= .5).mean()), float((y[said] == 1).mean())]
    return pl, out


if __name__ == "__main__":
    t = time.time(); got = {p: [] for p in P.PL}
    with Pool(5) as pool:
        for pl, o in pool.imap_unordered(one, [(p, r) for p in P.PL for r in range(RUNS)]): got[pl].append(o)
    m = lambda v: round(float(np.mean(v)), 3); out = {"runs": RUNS, "sites": {}}
    for pl, g in got.items():
        A = {k: m([o["A"][k] for o in g]) for k in g[0]["A"]} | {"first quarter, worst run": round(min(o["A"]["first quarter"] for o in g), 3)}
        B = {k: {"bats taken for not a bat": m([o["B"][k][0] for o in g]), "others taken for a bat": m([o["B"][k][1] for o in g]), "bats among the answers": m([o["B"][k][2] for o in g])} for k in g[0]["B"]}
        a, b = B["random, 100"], B["least sure, 100"]; won, cost = a["bats taken for not a bat"] - b["bats taken for not a bat"], b["others taken for a bat"] - a["others taken for a bat"]
        out["sites"][pl] = {"A": A, "B": B, "A passes": A["first quarter"] >= .6, "B passes": won >= .04 and cost <= .04, "B, points won and lost": [round(100 * won, 1), round(100 * cost, 1)]}
    out["A goes into Listen"], out["B goes into Listen"] = (all(s[k] for s in out["sites"].values()) for k in ("A passes", "B passes")); out["seconds"] = round(time.time() - t)
    where = HERE / "results/second_look.json"; where.write_text(json.dumps(out, indent=1), encoding="utf8"); print(json.dumps(out, indent=1))
