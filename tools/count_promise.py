"""Test 35, seen afterwards: does the count keep its word as it is built into Listen 0.7.0? The eight evenings of the test (passes and bats from
results/count_night.json), answers without mistakes, looked at after every single answer and stopped at the first "good enough".

python tools/count_promise.py      the screen, under a minute. Needs Listen next to this folder, under the name wildward-listen
"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE.parent / "wildward-listen"))
from listen import count
RUNS = 2500


def evening(job):
    name, N, K, seed = job; rng, inside, needed = np.random.default_rng(seed), 0, []
    for _ in range(RUNS):
        k, n = np.cumsum(rng.permutation(np.arange(N) < K)), count.FIRST
        while not (c := count._count(int(k[n - 1]), n, N))["good"]: n += 1
        inside += c["from"] <= K <= c["to"]; needed.append(n)
    return name, N, K, inside / RUNS, int(np.median(needed)), int(np.percentile(needed, 95))


if __name__ == "__main__":
    nights = json.loads((HERE / "results/count_night.json").read_text(encoding="utf8"))["nights"]
    jobs = [(name, r["passes"], round(r["passes"] * r["share"]) if "bats" not in r else r["bats"], i) for i, (name, r) in enumerate(nights.items())]
    with Pool(6) as p:
        for name, N, K, inside, middle, most in p.map(evening, jobs):
            print(f"{name}: {N} passes, {K} bats ({K / N:.0%}), truth inside {inside:.1%}, answers {middle} (median), {most} (95% of the runs)")
