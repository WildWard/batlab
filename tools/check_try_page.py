"""Does the try-it page of the website learn what Listen learns? The same answers go through site/try/learn.js (with node) and through scikit-learn with the settings of
Listen (engine.Survey.suggest), and the chances are compared. Also: how many of the other recordings are right, which is the number on the page, and the same with three more bats that are harder to tell apart.

python tools/check_try_page.py      needs node and site/try, made by tools/make_try_page.py"""
import json, subprocess, sys, warnings
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent.parent; SITE = HERE.parent / "site/try"
sys.path.insert(0, str(HERE / "tools"))
import jambi_test as J
NODE = """
const fs = require("fs"), { learn } = require(process.argv[1] + "/learn.js"); eval(fs.readFileSync(process.argv[1] + "/calls.js", "utf8").replace("const TRY", "globalThis.TRY"));
const b = fs.readFileSync(process.argv[1] + "/calls.bin"), v = new Int16Array(b.buffer, b.byteOffset, b.length / 2), n = TRY.calls.length, w = v.length / n;
const rows = TRY.calls.map((_, i) => [...Array.from(v.subarray(i * w, i * w + w), x => x * TRY.scale), ...TRY.measures[i], ...TRY.measures[i], ...TRY.measures[i]]);
const jobs = JSON.parse(fs.readFileSync(0, "utf8")), t = Date.now(), out = jobs.map(j => [...learn(rows, new Map(j.labels), j.ask)].map(([r, c]) => c));
console.log(JSON.stringify({ out, ms: (Date.now() - t) / jobs.length }));
"""

if __name__ == "__main__":
    warnings.filterwarnings("ignore"); rng = np.random.default_rng(5); js = (SITE / "calls.js").read_text(encoding="utf8"); d = json.loads(js[js.index("{"): js.rindex("}") + 1]); n = len(d["calls"]); bat = [c["bat"] for c in d["calls"]]
    E = np.frombuffer((SITE / "calls.bin").read_bytes(), "<i2").reshape(n, -1) * d["scale"]; F = np.array([[np.nan if v is None else v for v in r] for r in d["measures"]], float); X = np.hstack([E, F, F, F]); jobs = []
    open_ = [i for i, c in enumerate(d["calls"]) if not c.get("example")]; kinds = list(dict.fromkeys(bat))
    for t in range(60):
        two = [int(i) for k in kinds for i in rng.permutation([i for i in open_ if bat[i] == k])[:2]]; say = [(i, bat[i]) for i in two]
        if t % 4 == 1: say[0] = (say[0][0], kinds[-1])                                     # a mistake of the visitor
        if t % 4 == 2: say = [(i, kinds[0] if b == kinds[1] else b) for i, b in say]       # one bat never named
        if t % 4 == 3: say += [(int(i), bat[i]) for i in rng.permutation([i for i in open_ if i not in two])[:5]]   # some put right afterwards
        jobs.append({"labels": say, "ask": [i for i in open_ if i not in dict(say)]})
    got = json.loads(subprocess.run(["node", "-e", NODE, str(SITE)], input=json.dumps(jobs), capture_output=True, text=True, check=True).stdout); worst = same = total = 0; right = []
    for t, (j, out) in enumerate(zip(jobs, got["out"])):
        ix, y = [i for i, _ in j["labels"]], np.array([b for _, b in j["labels"]]); m = J.model(); m.set_params(logisticregression__tol=1e-10, logisticregression__max_iter=20000).fit(X[ix], y, logisticregression__sample_weight=np.full(len(ix), 3.0))
        P = m.predict_proba(X[j["ask"]]); Q = np.array([[o[c] for c in m.classes_] for o in out]); worst = max(worst, float(np.abs(P - Q).max())); same += int((P.argmax(1) == Q.argmax(1)).sum()); total += len(P)
        if t % 4 == 0: right.append(float(np.mean([m.classes_[q] == bat[i] for q, i in zip(Q.argmax(1), j["ask"])])))
    from name_a_few import load
    man = json.loads((HERE / "data/dataset/SEA_full/manifest.json").read_text(encoding="utf8")); E2, _, y2, _, _ = load(); F2 = np.load(HERE / "data/windows/SEA_full_measured_final.npz")["F"].astype(float); X2 = np.hstack([E2, np.repeat(F2, 3, axis=1)]); free = np.array([m["access"] == "CC BY 4.0" for m in man]); hard = []
    for _ in range(40):
        tr, te = [], []
        for k in kinds + ["Scotophilus heathii", "Pipistrellus javanicus", "Rhinolophus chaseni"]: p = rng.permutation(np.flatnonzero(free & (y2 == k)))[1:10]; tr += p[:2].tolist(); te += p[2:].tolist()
        hard.append(float((J.model().fit(X2[tr], y2[tr], logisticregression__sample_weight=np.full(len(tr), 3.0)).predict(X2[te]) == y2[te]).mean()))
    print(f"eight bats, two right names of each: {np.mean(hard):.1%} of the others right")
    print(f"{len(jobs)} sets of answers, {total} recordings: the same bat in {same}, largest difference of a chance {worst:.5f}, {got['ms']:.0f} ms each"); print(f"two right names of each bat: {np.mean(right):.1%} of the others right ({min(right):.0%} to {max(right):.0%})")
