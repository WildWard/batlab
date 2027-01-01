"""Test 35: count a night from random answers (rules: PROTOCOL_COUNT.md). Needs data/jambi (tools/jambi_passes.py and the annotations).

python tools/count_night.py      results/count_night.json and the screen, under a minute
"""
import json, sys
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "tools"))
import jambi_test as J
RUNS, START, STEP = 200, 100, 10


def nights(sites):
    """{site and night: one 1 or 0 per pass}"""
    T, out = J.tags(), defaultdict(list)
    for f, r in sorted(J.recs().items()):
        if r["sr"] != 192000 or J.place(f) not in sites: continue
        day, hour = f.rsplit(".", 1)[0].split("_")[-2:]; start = datetime.strptime(day + hour, "%Y%m%d%H%M%S"); bats = [t for t in T.get(f, []) if J.is_bat(t)]
        for p in r["passes"]: out[f"{J.place(f)} {(start + timedelta(seconds=p[0]) - timedelta(hours=12)).date()}"].append(int(any(min(p[1], t["b"]) > max(p[0], t["a"]) for t in bats)))
    return {k: np.array(v) for k, v in out.items() if len(v) >= 1000}


def interval(k, n, N, z=1.96):
    """Wilson's 95% interval of a share, for n answers out of a night of N passes"""
    if n >= N: return k / n, k / n
    m = n * (N - 1) / (N - n); p = k / n; d = 1 + z * z / m; c = (p + z * z / (2 * m)) / d; h = z * np.sqrt(p * (1 - p) / m + z * z / (4 * m * m)) / d
    return c - h, c + h


def run(y, goal, rng, wrong=0.0):
    N = len(y); said = y[rng.permutation(N)]; said = np.where(rng.random(N) < wrong, 1 - said, said); hits = np.cumsum(said); n = START
    while True:
        n = min(n, N); k = int(hits[n - 1]); a, b = interval(k, n, N)
        if k and (b - a) / 2 <= goal * k / n or n == N: return n, k / n * N, a * N, b * N
        n += STEP


if __name__ == "__main__":
    rng = np.random.default_rng(35); out = {"runs": RUNS, "nights": {}}
    for name, y in nights(("BP2", "BP3")).items():
        true = int(y.sum()); row = out["nights"][name] = {"passes": len(y), "bats": true, "share": round(float(y.mean()), 3)}
        for label, goal, wrong in (("20%", .2, 0), ("10%", .1, 0), ("30%", .3, 0), ("20%, one answer in twenty wrong", .2, .05)):
            R = [run(y, goal, rng, wrong) for _ in range(RUNS)]; e = np.array([abs(r[1] - true) / true for r in R])
            row[label] = {"answers, median": int(np.median([r[0] for r in R])), "answers, 9 of 10 runs": int(np.percentile([r[0] for r in R], 90)), "truth inside": round(float(np.mean([r[2] <= true <= r[3] for r in R])), 3), "error, median": round(float(np.median(e)), 3), "error, 9 of 10 runs": round(float(np.percentile(e, 90)), 3)}
    n = out["nights"].values(); out["middle night, answers"] = float(np.median([x["20%"]["answers, median"] for x in n])); out["truth inside, worst night"] = min(x["20%"]["truth inside"] for x in n)
    out["yes"] = bool(out["truth inside, worst night"] >= .9 and out["middle night, answers"] <= 350)
    (HERE / "results/count_night.json").write_text(json.dumps(out, indent=1), encoding="utf8")
    for k, x in out["nights"].items(): print(k, x["passes"], "passes,", x["bats"], "bats", x["share"], "|", *(f"{g}: {x[g]['answers, median']} answers, truth inside {x[g]['truth inside']:.0%}, error {x[g]['error, 9 of 10 runs']:.0%} |" for g in ("20%", "10%", "30%", "20%, one answer in twenty wrong")))
    print({k: v for k, v in out.items() if k != "nights"})
