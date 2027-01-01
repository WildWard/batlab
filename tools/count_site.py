"""Test 35, looked at after the result and deciding nothing: does the same count work for all nights of a site together?

python tools/count_site.py      results/count_site.json and the screen, under a minute. Also checks that the answers for the site are, night by
                                night, the first ones in that night's own order, so that both counts can use them."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "tools"))
import count_night as C

if __name__ == "__main__":
    rng, out = np.random.default_rng(351), {"runs": C.RUNS, "sites": {}}
    for site in ("BP1", "BP2", "BP3"):
        N = {k: v for k, v in C.nights((site,)).items()}; y = np.concatenate(list(N.values())); night = np.concatenate([np.full(len(v), i) for i, v in enumerate(N.values())]); true = int(y.sum())
        for label, goal in (("20%", .2), ("10%", .1)):
            R = [C.run(y, goal, rng) for _ in range(C.RUNS)]
            out["sites"].setdefault(site, {"nights": len(N), "passes": len(y), "share": round(float(y.mean()), 3)})[label] = {"answers, median": int(np.median([r[0] for r in R])), "truth inside": round(float(np.mean([r[2] <= true <= r[3] for r in R])), 3), "error, 9 of 10 runs": round(float(np.percentile([abs(r[1] - true) / true for r in R], 90)), 3)}
        line = rng.random(len(y)); first = np.argsort(line)[:300]     # one fixed order for the whole site
        for i in range(len(N)):
            own = np.flatnonzero(night == i); own = own[np.argsort(line[own])]; mine = [j for j in first if night[j] == i]; assert list(own[:len(mine)]) == mine
    (HERE / "results/count_site.json").write_text(json.dumps(out, indent=1), encoding="utf8"); print(json.dumps(out, indent=1))
