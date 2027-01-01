"""Test 34: may "not a bat" win with a quarter of the votes? (rules: PROTOCOL_BAT_OR_NOT.md) Needs data/jambi/bat_or_not.npz and data/windows/library_passes.npz from tools/is_it_a_bat.py.

python tools/split_vote.py      results/split_vote.json and the screen, about a minute. It runs the suggest() of the Listen next door with the new rule put into its
                                source: the first of its three best answers is what the old rule says.
"""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import json, sys, tempfile, time, warnings
from multiprocessing import Pool
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "tools"))
import jambi_test as J
PL, RUNS = ("BP1", "BP2", "BP3"), 4
WAYS = {"25 random": (25, None), "100 random": (100, None), "30 no bat, 10 bats": (30, 10), "75 no bat, 25 bats": (75, 25)}
NAMES = {"Pipistrellus stenopterus": "Pipistrellus stenopterus", "Rhinolophus sedulus": "Rhinolophus sedulus", "B bat call": "Scotophilus", "C bat call": "Myotis"}   # the last two stand in for sound types


def load(pl):
    z = np.load(J.J / "bat_or_not.npz"); T, R = J.tags(), J.recs(); ix, y, who, S = [], [], [], []
    for n, (f, i, k) in enumerate(json.loads(str(z["rows"]))):
        if J.place(f) != pl: continue
        p = R[f]["passes"][i]; over = [t for t in T.get(f, []) if min(p[1], t["b"]) > max(p[0], t["a"]) and J.is_bat(t)]; fits = [t for t in over if J.in_box(p, t)]
        ix.append(n); y.append(k if not k or fits else -1); who.append(NAMES.get((fits or over or [{"name": ""}])[0]["name"], "Hipposideros")); S.append(p[4] or {})
    return z["E"][ix], np.array(y), who, S


def one(job):
    warnings.filterwarnings("ignore"); pl, lib, way, r = job
    from listen import calls, engine, names
    line = "            n, k = dict(nothing), int(pr.argmax())\n"; src = Path(engine.__file__).read_text(encoding="utf8"); assert src.count(line) == 1, "Listen has changed here"
    src = src.replace(line, line + "            if names.is_noise(str(clf.classes_[k])) and pr[k] < .5: k = int(np.where(np.arange(len(pr)) == k, -1, pr).argmax())   # the new rule\n"); exec(compile(src, engine.__file__, "exec"), engine.__dict__)
    E, y, who, S = load(pl); s = engine.Survey(Path(tempfile.mkdtemp())); s.emb = E; s.species_bands = lambda: {}; s.flag_unusual = lambda *a: None
    if lib:
        L = np.load(HERE / "data/windows/library_passes.npz"); sp = [names.clean(i[1]) for i in json.loads(str(L["info"]))]; s.reference = {"X": L["E"], "F": L["F"].astype(np.float32), "y": np.array(sp), "species": sorted(set(sp))}
    s.passes = [{"id": n, "label": None, "suggestion": None, "confidence": None, "measures": m, "sound": calls.sound_type(m)} for n, m in enumerate(S)]
    rng = np.random.default_rng([34, PL.index(pl), list(WAYS).index(way), r]); a, b = WAYS[way]; mix = rng.permutation(len(y)); said = mix[:a] if b is None else np.r_[mix[y[mix] == 0][:a], mix[y[mix] == 1][:b]]
    for n in said: s.passes[n]["label"] = names.NOT_A_BAT if y[n] == 0 else who[n]
    s.suggest(); rest = np.setdiff1d(np.arange(len(y)), said); t = y[rest]; top = lambda p: p["top"][0][0] if p["top"] else None
    old, new = (np.array([names.is_noise(x(s.passes[n])) for n in rest]) for x in (top, lambda p: p["suggestion"])); return pl, lib, way, [float(v) for q in (old, new) for v in (q[t == 1].mean(), (~q[t == 0]).mean())]


if __name__ == "__main__":
    t0 = time.time(); got = {}
    with Pool(6) as pool:
        for pl, lib, way, v in pool.imap_unordered(one, [(p, l, w, r) for l in (True, False) for w in WAYS for p in PL for r in range(RUNS)]): got.setdefault(("library" if lib else "no library", way), []).append((pl, *v))
    out = {}
    for (lib, way), v in got.items():
        m = np.mean([np.mean([x[1:] for x in v if x[0] == p], 0) for p in PL], 0); err = [(m[0] + m[1]) / 2, (m[2] + m[3]) / 2]
        out.setdefault(lib, {})[way] = {"old": {"bats lost": round(float(m[0]), 3), "noise kept": round(float(m[1]), 3)}, "new": {"bats lost": round(float(m[2]), 3), "noise kept": round(float(m[3]), 3)}, "error, points less": round(float(100 * (err[0] - err[1])), 1),
                                          "by site, points less": {p: round(float(100 * np.mean([(x[1] + x[2] - x[3] - x[4]) / 2 for x in v if x[0] == p])), 1) for p in PL}}
    L, N = ([x["error, points less"] for x in out[k].values()] for k in ("library", "no library")); out["goes into Listen"] = bool(np.mean(L) >= 3 and min(L) >= -1 and min(N) >= -1); out["library, mean points less"] = round(float(np.mean(L)), 1); out["seconds"] = round(time.time() - t0)
    (HERE / "results/split_vote.json").write_text(json.dumps(out, indent=1), encoding="utf8"); print(json.dumps(out, indent=1))
