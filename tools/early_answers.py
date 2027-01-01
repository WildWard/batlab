"""Tests 32 to 34, seen afterwards: how many bats does Listen take for "not a bat" after the first few answers of a survey?

With the app's own code (engine.Survey.suggest) on the 2,000 passes of each of the three sites, as in tools/split_vote.py. Needs data/jambi and
Listen next to this folder, under the name wildward-listen.

python tools/early_answers.py      results/early_answers.json and the screen, about a minute
"""
import json, os, sys, tempfile, warnings
from multiprocessing import Pool
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
HERE = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(HERE / "tools"), str(HERE.parent / "wildward-listen")]
RUNS, SITES, ANSWERS = 12, ("BP1", "BP2", "BP3"), [(10, 3), (20, 5), (30, 10), (10, 10)]     # not a bat, bats


def one(job):
    """One user: so many passes marked "not a bat", so many bats named. What happens to the passes nobody has answered?"""
    site, library, (no, yes), run = job; warnings.filterwarnings("ignore")
    import split_vote as V
    from listen import calls, engine, names
    E, y, who, S = V.load(site); s = engine.Survey(Path(tempfile.mkdtemp())); s.emb, s.species_bands, s.flag_unusual = E, lambda: {}, lambda *a: None
    if library:
        L = np.load(HERE / "data/windows/library_passes.npz"); kinds = [names.clean(i[1]) for i in json.loads(str(L["info"]))]; s.reference = {"X": L["E"], "F": L["F"].astype(np.float32), "y": np.array(kinds), "species": sorted(set(kinds))}
    s.passes = [{"id": n, "label": None, "suggestion": None, "confidence": None, "measures": m, "sound": calls.sound_type(m)} for n, m in enumerate(S)]
    line = np.random.default_rng([2027, SITES.index(site), no, yes, run]).permutation(len(y)); said = np.r_[line[y[line] == 0][:no], line[y[line] == 1][:yes]]
    for n in said: s.passes[n]["label"] = names.NOT_A_BAT if y[n] == 0 else who[n]
    s.suggest(); rest = np.setdiff1d(np.arange(len(y)), said); left = np.array([names.is_noise(s.passes[n]["suggestion"]) for n in rest])
    return library, f"{no} no bat, {yes} bats", float(left[y[rest] == 1].mean()), float((~left[y[rest] == 0]).mean())


if __name__ == "__main__":
    jobs = [(site, library, a, run) for library in (False, True) for a in ANSWERS for site in SITES for run in range(RUNS)]; out = {"runs for each site": RUNS}
    with Pool(8) as p: got = p.map(one, jobs, chunksize=3)
    for library in (False, True):
        for no, yes in ANSWERS:
            who = f"{no} no bat, {yes} bats"; v = np.array([g[2:] for g in got if g[:2] == (library, who)]); key = ("library, " if library else "no library, ") + who
            out[key] = {"bats lost": round(float(v[:, 0].mean()), 3), "lowest and highest run": [round(float(v[:, 0].min()), 2), round(float(v[:, 0].max()), 2)], "others kept": round(float(v[:, 1].mean()), 3)}; print(key, out[key])
    (HERE / "results/early_answers.json").write_text(json.dumps(out, indent=1), encoding="utf8")
