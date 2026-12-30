"""Test 16b: how solid is each per-species figure, and do the confidently wrong species share a genus?

Asked by Smilla Emneryd on the WILDLABS thread (14 Dec 2026). Works on the rows that
tools/per_species.py wrote, so nothing is retrained.

1. Wilson 95% interval per species. The five repeats reuse the same recordings, so the interval
   uses the number of RECORDINGS as n, not the number of answers (that would look far too certain).
   A recording counts as the share of repeats in which it was named right.
2. Of the answers given with a confidence above the "answers half" level, how many are wrong,
   by genus, and does the genus explain more than chance? (genus labels shuffled between species)
Usage: python tools/per_species_ci.py [name]
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
Z = 1.959964


def wilson(p: float, n: int):
    d = 1 + Z * Z / n
    mid = (p + Z * Z / (2 * n)) / d
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def between_share(values, weights, groups):
    """Share of the weighted spread between species that lies between genera."""
    v, w, g = np.array(values), np.array(weights, float), np.array(groups)
    m = np.average(v, weights=w)
    total = (w * (v - m) ** 2).sum()
    between = sum(w[g == k].sum() * (np.average(v[g == k], weights=w[g == k]) - m) ** 2 for k in np.unique(g))
    return between / total


def main(name="SEA_full"):
    rows = [r for r in json.loads((ROOT / "results" / f"per_species_{name}_rows.json").read_text(encoding="utf8"))
            if r["model"] == "listen"]
    sure = float(np.sort([r["conf"] for r in rows])[::-1][round(0.5 * len(rows)) - 1])
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["truth"]][r["rec"]].append((r["guess"] == r["truth"], r["conf"] >= sure))
    out = []
    for sp, recs in by.items():
        n = len(recs)
        p = float(np.mean([np.mean([h for h, _ in v]) for v in recs.values()]))
        lo, hi = wilson(p, n)
        ans = [h for v in recs.values() for h, s in v if s]
        srec = sum(any(s for _, s in v) for v in recs.values())
        out.append(dict(species=sp, genus=sp.split()[0], n=n, recall=p, lo=lo, hi=hi,
                        sure_answers=len(ans), sure_recordings=srec,
                        sure_wrong=(1 - float(np.mean(ans))) if ans else None))
    out.sort(key=lambda r: (r["recall"], r["species"]))
    big = [r for r in out if r["n"] >= 8]
    print(f"{len(rows)} answers, sure level {sure:.3f}, {len(out)} species, {len(big)} with 8+ recordings")
    for r in out:
        sw = "  -" if r["sure_wrong"] is None else f"{r['sure_wrong']:4.0%}"
        print(f"  {r['species']:32s} n={r['n']:2d}  {r['recall']:4.0%}  [{r['lo']:4.0%} to {r['hi']:4.0%}]"
              f"   sure: {r['sure_recordings']:2d} recordings, wrong {sw}")
    print("clearly above half (whole interval > 50%):", sum(r["lo"] > .5 for r in big), [r["species"] for r in big if r["lo"] > .5])
    print("clearly below half (whole interval < 50%):", sum(r["hi"] < .5 for r in big), [r["species"] for r in big if r["hi"] < .5])
    print("cannot tell:", sum(r["lo"] <= .5 <= r["hi"] for r in big))
    print("mean interval width:", round(float(np.mean([r["hi"] - r["lo"] for r in big])), 2))
    g = defaultdict(lambda: [0, 0, set(), 0])
    for r in out:
        if r["sure_answers"]:
            e = g[r["genus"]]
            e[0] += r["sure_answers"]; e[1] += round(r["sure_wrong"] * r["sure_answers"]); e[2].add(r["species"]); e[3] += r["sure_recordings"]
    print("\nwrong among the confident answers, by genus of the true species")
    for k, (a, w, s, nr) in sorted(g.items(), key=lambda kv: -kv[1][1] / kv[1][0]):
        print(f"  {k:16s} {len(s):2d} species {nr:3d} recordings {a:4d} answers  wrong {w / a:4.0%}")
    use = [r for r in out if r["sure_recordings"] >= 3]
    v = [r["sure_wrong"] for r in use]; w = [r["sure_recordings"] for r in use]; gs = [r["genus"] for r in use]
    obs = between_share(v, w, gs)
    rng = np.random.default_rng(0)
    null = [between_share(v, w, rng.permutation(gs)) for _ in range(10000)]
    print(f"\n{len(use)} species with 3+ confident recordings: genus explains {obs:.0%} of the spread, "
          f"shuffled {np.mean(null):.0%}, p={np.mean(np.array(null) >= obs):.3f}")
    print("confidently wrong half the time or nearly (>=40%):",
          [(r["species"], r["sure_recordings"], round(r["sure_wrong"], 2)) for r in sorted(use, key=lambda r: -r["sure_wrong"]) if r["sure_wrong"] >= .4])
    # The user only sees the SUGGESTED name, so the same question from that side. Species that are never scored
    # as truth (their own sites never fall into a scorable fold) are left out: every suggestion of them is wrong by design.
    truths = set(by)
    print("suggested but never scored, left out:", sorted({r["guess"] for r in rows} - truths))
    sug = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["conf"] >= sure and r["guess"] in truths:
            sug[r["guess"]][r["rec"]].append(r["guess"] != r["truth"])
    t = {k: (len(v), float(np.mean([x for h in v.values() for x in h]))) for k, v in sug.items() if len(v) >= 3}
    v, w, gs = [x for _, x in t.values()], [n for n, _ in t.values()], [k.split()[0] for k in t]
    obs, rng = between_share(v, w, gs), np.random.default_rng(0)
    null = [between_share(v, w, rng.permutation(gs)) for _ in range(10000)]
    print(f"by suggested name, {len(t)} species: genus explains {obs:.0%}, shuffled {np.mean(null):.0%}, p={np.mean(np.array(null) >= obs):.3f}")
    for k, (n, x) in sorted(t.items(), key=lambda kv: -kv[1][1]):
        print(f"  suggested {k:32s} {n:2d} recordings  wrong {x:4.0%}")
    cw = defaultdict(int)
    for r in rows:
        if r["conf"] >= sure and r["guess"] != r["truth"]:
            cw[r["guess"].split()[0] == r["truth"].split()[0]] += 1
    print("confident wrong answers: same genus", cw[True], "other genus", cw[False])
    (ROOT / "results" / f"per_species_ci_{name}.json").write_text(json.dumps(out, indent=1), encoding="utf8")


if __name__ == "__main__":
    main(*sys.argv[1:])
