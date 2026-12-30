"""Test 16 again at places that are really new: how solid is each species, do confident mistakes share a genus, and does "answer only when sure" still help?

The table of Test 16 kept place names out of the training, and many of those lie next door to a place that was used (Test 18). Here the row "New place, nothing named"
of the finished program is taken apart by species: 5 km or more between the test and every training place, five repeats of five folds, Listen 0.6.0.
Intervals (Wilson, 95%) count recordings, not answers, as in per_species_ci.py.

python tools/per_species_new_places.py      -> results/per_species_new_places.json
"""
import json, os, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
from collections import defaultdict
from multiprocessing import Pool
import numpy as np
import better_names as B
import final_listen as L
from name_a_few import load
from per_species_ci import between_share, wilson


def job(a):
    warnings.filterwarnings("ignore"); s, f = a; E, _, y, place, _ = load(); F = np.load(B.W / "SEA_full_measured_final.npz")["F"].astype(float)
    tr, te = B.split(place, s, 5)[f]; te = te[np.isin(y[te], y[tr])]
    return [(int(i), str(y[i]), str(three[0]), float(q)) for i, (three, q) in zip(te, L.listen(E, F, y, tr, te))]


def genus(rows, sure, truths):
    """Among confident suggestions: is the share of mistakes a matter of the suggested genus? Shuffled between species 10,000 times."""
    sug = defaultdict(lambda: defaultdict(list))
    for i, t, g, q in rows:
        if q >= sure and g in truths: sug[g][i].append(g != t)
    t = {k: (len(v), float(np.mean([x for h in v.values() for x in h]))) for k, v in sug.items() if len(v) >= 3}; v, w, gs = [x for _, x in t.values()], [n for n, _ in t.values()], [k.split()[0] for k in t]
    rng = np.random.default_rng(0); obs = between_share(v, w, gs); null = np.array([between_share(v, w, rng.permutation(gs)) for _ in range(10000)])
    by = defaultdict(lambda: defaultdict(list))
    for i, tr, g, q in rows:
        if q >= sure and g in truths: by[g.split()[0]][i].append(g != tr)
    return {"species": len(t), "genus explains": round(float(obs), 2), "shuffled": round(float(null.mean()), 2), "p": round(float((null >= obs).mean()), 3),
            "wrong by suggested genus": {k: [round(float(np.mean([x for h in r.values() for x in h])), 2), len(r)] for k, r in sorted(by.items())}}


def look(rows):
    conf = np.sort([r[3] for r in rows])[::-1]; hit = lambda q: round(float(np.mean([g == t for _, t, g, c in rows if c >= q])), 3); half, third = (float(conf[round(n * len(rows)) - 1]) for n in (1 / 2, 1 / 3))
    by = defaultdict(lambda: defaultdict(list))
    for i, t, g, q in rows: by[t][i].append(g == t)
    table = []
    for sp, r in by.items(): n, p = len(r), float(np.mean([np.mean(v) for v in r.values()])); lo, hi = wilson(p, n); table.append({"species": sp, "recordings": n, "right": round(p, 3), "from": round(lo, 3), "to": round(hi, 3)})
    big = [r for r in table if r["recordings"] >= 8]
    return {"recordings": len({r[0] for r in rows}), "species": len(by), "right, all answers": hit(0), "right, surest half": hit(half), "right, surest third": hit(third), "species with 8 or more recordings": len(big),
            "clearly right": sorted(r["species"] for r in big if r["from"] > .5), "clearly wrong": sorted(r["species"] for r in big if r["to"] < .5), "cannot tell": sum(r["from"] <= .5 <= r["to"] for r in big),
            "typical width": round(float(np.mean([r["to"] - r["from"] for r in big])), 2), "genus": genus(rows, half, set(by)), "table": sorted(table, key=lambda r: (-r["right"], r["species"]))}


if __name__ == "__main__":
    with Pool(6) as p: new = sum(p.map(job, [(s, f) for s in range(5) for f in range(5)]), [])
    old = [(r["rec"], r["truth"], r["guess"], r["conf"]) for r in json.loads((B.ROOT / "results/per_species_SEA_full_rows.json").read_text(encoding="utf8")) if r["model"] == "listen"]
    y, place = load()[2:4]; one = sorted(s for s in set(y) if len(set(place[y == s])) == 1)
    out = {"really new places": look(new), "Test 16, place names": {k: v for k, v in look(old).items() if k != "table"}, "species recorded at one place only": one}
    (B.ROOT / "results/per_species_new_places.json").write_text(json.dumps(out, indent=1), encoding="utf8"); print(json.dumps({k: ({a: b for a, b in v.items() if a != "table"} if isinstance(v, dict) else v) for k, v in out.items()}, indent=1)); [print(r) for r in out["really new places"]["table"]]
