"""Test 17, steps 2 and 3: match passes to the experts' tags, embed the chosen ones with Perch, score (rules: PROTOCOL_JAMBI.md).

python tools/jambi_test.py embed    choose the passes (fixed seed) and write data/jambi/chosen.npz
python tools/jambi_test.py score    all numbers to results/jambi_test.json and the screen
"""
import csv, json, sys, time, warnings
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE.parent / "wildward-listen"))
J = HERE / "data/jambi"
CLASSES = {"B bat call": "B", "C bat call": "C", "Pipistrellus stenopterus": "P. stenopterus", "Rhinolophus sedulus": "R. sedulus", "2 - insect": "insect"}
BATS = ("bat call", "Pipistrellus", "Rhinolophus", "RHINOLOPHIDAE", "Hipposideros", "Kerivoula")
MARGIN = 3.0


def place(f): return f.split("_")[0]
def is_bat(tag): return any(b in tag["name"] for b in BATS)


def tags():
    out = defaultdict(list)
    for a in csv.DictReader(open(J / "annotations_c34_2026-12-30.csv", encoding="utf-8-sig")):
        name = a["taxon_scientific_name"] or a["animal_sound_type"]
        out[a["media_name"]].append({"a": float(a["min_x"]), "b": float(a["max_x"]), "lo": float(a["min_y"]) / 1e3, "hi": float(a["max_y"]) / 1e3,
                                     "name": name, "sure": a["uncertain"] != "True"})
    return out


def recs():
    return {r["file"]: r for r in (json.loads(l) for l in open(J / "passes.jsonl", encoding="utf8"))}


def in_box(p, t):
    f = [p[2], (p[4] or {}).get("f_char_khz")]
    return any(x is not None and t["lo"] - MARGIN <= x <= t["hi"] + MARGIN for x in f)


def covered(p, ts):
    """Seconds of the pass that lie inside any of the tags."""
    iv = sorted((max(p[0], t["a"]), min(p[1], t["b"])) for t in ts)
    tot, end = 0.0, p[0]
    for a, b in iv:
        if b > max(a, end):
            tot, end = tot + b - max(a, end), b
    return tot


def klass(p, ts, freq):
    """(class or None, why not)"""
    hit = [t for t in ts if min(p[1], t["b"]) > max(p[0], t["a"]) and (not freq or in_box(p, t))]
    if not hit:
        return None, "no tag"
    names = {t["name"] for t in hit}
    if len(names) > 1:
        return None, "several classes"
    if covered(p, hit) < 0.5 * (p[1] - p[0]):
        return None, "less than half covered"
    return CLASSES.get(next(iter(names)), "other"), ""


def choose():
    T, R, rng = tags(), recs(), np.random.default_rng(17)
    rows, why = [], {"time": Counter(), "freq": Counter()}
    for f, r in sorted(R.items()):
        for i, p in enumerate(r["passes"]):
            ts = T.get(f, [])
            a, wa = klass(p, ts, False); b, wb = klass(p, ts, True)
            why["time"][a or wa] += 1; why["freq"][b or wb] += 1
            over = [t for t in ts if min(p[1], t["b"]) > max(p[0], t["a"])]
            # Part 3: a bat tag over at least half of it, or nothing but insects / nothing at all
            bat = 1 if covered(p, [t for t in over if is_bat(t)]) >= .5 * (p[1] - p[0]) and any(map(is_bat, over)) else 0 if not any(is_bat(t) for t in over) else -1
            if r["sr"] == 192000:
                rows.append({"f": f, "i": i, "place": place(f), "time": a, "freq": b, "bat": bat})
    pick = set()
    for key in ("time", "freq"):
        for c in ("B", "C", "P. stenopterus", "R. sedulus", "insect"):
            for pl in ("BP1", "BP2", "BP3"):
                ix = [n for n, r in enumerate(rows) if r[key] == c and r["place"] == pl]
                ix = sorted(rng.permutation(ix)[:150].tolist()) if ix else []
                for n in ix: rows[n].setdefault("sets", []).append(f"{key}:{c}")
                pick |= set(ix)
    for v in (0, 1):
        for pl in ("BP1", "BP2", "BP3"):
            ix = [n for n, r in enumerate(rows) if r["bat"] == v and r["place"] == pl]
            ix = sorted(rng.permutation(ix)[:300].tolist())
            for n in ix: rows[n].setdefault("sets", []).append(f"bat:{v}")
            pick |= set(ix)
    return [rows[n] for n in sorted(pick)], {k: dict(v) for k, v in why.items()}, R


def embed_all():
    from listen import calls, detect, embed
    rows, why, R = choose()
    print(len(rows), "passes chosen;", why, flush=True)
    E, F, t0, buf, own = np.zeros((len(rows), 1536), np.float32), [], time.time(), [], []
    def flush():
        if buf:
            W, o = embed.embed(buf), np.array(own)
            for n in set(own): E[n] = W[o == n].mean(axis=0)
            buf.clear(); own.clear()
    for n, r in enumerate(rows):
        p = R[r["f"]]["passes"][r["i"]]; F.append(calls.feature_vector(p[4]))
        rec = detect.Recording(J / "audio" / r["f"]); o = max(0.0, p[0] - .6); x = rec.segment(o, p[1] + .6)
        w = detect.pass_windows(x, detect.Pass(r["f"], p[0], p[1], p[2], 0, p[3]), offset=o); buf += w; own += [n] * len(w)
        if len(buf) >= 48:
            flush(); print(f"{n + 1}/{len(rows)} {time.time() - t0:.0f} s", flush=True)
    flush()
    np.savez_compressed(J / "chosen.npz", E=E, F=np.array(F), rows=json.dumps(rows), why=json.dumps(why))


def model():
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    # exactly Listen's own (engine.Survey.suggest)
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), LogisticRegression(max_iter=4000, C=0.05, class_weight="balanced"))


def spread(ix, recs_, k, rng):
    """k of the passes ix, from as many different recordings as possible."""
    by = defaultdict(list)
    for i in rng.permutation(ix): by[recs_[i]].append(int(i))
    order, out = list(rng.permutation(list(by))), []
    while len(out) < min(k, len(ix)):
        for f in order:
            if by[f] and len(out) < k: out.append(by[f].pop())
    return out


def boot(values_by_rec, stat, rng, n=2000):
    keys = list(values_by_rec); s = [stat([v for k in rng.choice(len(keys), len(keys)) for v in values_by_rec[keys[k]]]) for _ in range(n)]
    s = [x for x in s if x is not None]; return [round(float(np.percentile(s, q)), 3) for q in (2.5, 97.5)]


def score():
    warnings.filterwarnings("ignore")
    from sklearn.metrics import roc_auc_score
    T, R, rng, out = tags(), recs(), np.random.default_rng(170), {}
    # ---- part 1
    found = defaultdict(lambda: defaultdict(list)); n_pass = untag = 0; secs = 0.0
    for f, r in R.items():
        ts = T.get(f, []); secs += r["seconds"]; n_pass += len(r["passes"]); untag += sum(klass(p, ts, False)[1] == "no tag" for p in r["passes"])
        for t in ts:
            if not is_bat(t) or not t["sure"] or (t["b"] - t["a"] < .3 and "Rhinolophus" not in t["name"]): continue
            over = [p for p in r["passes"] if min(p[1], t["b"]) > max(p[0], t["a"])]; a, b = bool(over), any(in_box(p, t) for p in over)
            for key in ("all bats", CLASSES.get(t["name"], "other bats"), "recorder " + f.split("_")[1]): found[key][f].append((a, b))
    mean = lambda j: (lambda v: float(np.mean([x[j] for x in v])) if v else None)
    out["found"] = {k: {"tags": sum(map(len, v.values())), "time": round(mean(0)(sum(v.values(), [])), 3), "time_ci": boot(v, mean(0), rng),
                        "time_and_frequency": round(mean(1)(sum(v.values(), [])), 3), "tf_ci": boot(v, mean(1), rng)} for k, v in found.items()}
    out["passes"] = {"n": n_pass, "hours": round(secs / 3600, 1), "without_tag": untag}
    z = np.load(J / "chosen.npz"); rows = json.loads(str(z["rows"])); E, F = z["E"], z["F"]; out["matching"] = json.loads(str(z["why"]))
    X = {"Listen": np.hstack([E, np.repeat(F, 3, axis=1)]), "measurements": F, "frequency": F[:, :1], "Perch alone": E}
    fr, pl = np.array([r["f"] for r in rows]), np.array([r["place"] for r in rows]); PL = ("BP1", "BP2", "BP3")
    # ---- part 2
    for key in ("time", "freq"):
        for without_pilot in (False, True):
            cls = [c for c in ("B", "C", "P. stenopterus", "insect", "R. sedulus")]
            y = np.array([next((s.split(":")[1] for s in r.get("sets", []) if s.startswith(key + ":")), "") for r in rows])
            ok = np.array([not (without_pilot and r["f"].startswith("BP1_PC")) for r in rows]); y[~ok] = ""
            cls = [c for c in cls if c != "R. sedulus" or sum((y[pl == p] == c).sum() >= 10 for p in PL) >= 2]
            res = {"n": {c: {p: int((y[pl == p] == c).sum()) for p in PL} for c in cls}}
            for k in (1, 2, 5, 10, 20, 40):
                acc = {m: defaultdict(list) for m in X}; hits = defaultdict(lambda: defaultdict(list)); sure = []; conf = Counter()
                for p in PL:
                    te = np.flatnonzero((pl == p) & (y != "")); r2 = np.random.default_rng([k, PL.index(p)])
                    here = [c for c in cls if (y[te] == c).any()]; te = te[np.isin(y[te], here)]
                    for _ in range(20):
                        tr = sum((spread(np.flatnonzero((pl != p) & (y == c)), fr, k, r2) for c in cls if ((pl != p) & (y == c)).any()), [])
                        for m, M in X.items():
                            clf = model().fit(M[tr], y[tr]); P = clf.predict_proba(M[te]); g = clf.classes_[P.argmax(1)]
                            acc[m][p].append(np.mean([(g[y[te] == c] == c).mean() for c in here]))
                            if k == 10:
                                for i, a in zip(te, g): hits[m][fr[i]].append((y[i], a == y[i]))
                                if m == "Listen":
                                    sure += [(q >= .7, a == b) for q, a, b in zip(P.max(1), g, y[te])]; conf.update(zip(y[te], g))
                res[f"k={k}"] = {m: {"mean": round(float(np.mean([np.mean(v) for v in d.values()])), 3), **{p: round(float(np.mean(d[p])), 3) for p in PL}} for m, d in acc.items()}
                if k == 10:
                    bal = lambda v: (lambda by: float(np.mean([np.mean(x) for x in by.values()])) if len(by) == len(cls) else None)({c: [h for y_, h in v if y_ == c] for c in cls if any(y_ == c for y_, _ in v)})
                    res["k=10 intervals"] = {m: boot(hits[m], bal, rng, 1000) for m in X}
                    both = {f: [(a, b) for a, b in zip(hits["Listen"][f], hits["frequency"][f])] for f in hits["Listen"]}
                    res["k=10 Listen minus frequency"] = boot(both, lambda v: (lambda a, b: None if a is None or b is None else a - b)(bal([x[0] for x in v]), bal([x[1] for x in v])), rng, 1000)
                    s = [h for q, h in sure if q]; res["shown 70% or more"] = {"share": round(len(s) / len(sure), 3), "right": round(float(np.mean(s)), 3) if s else None}
                    res["confusion"] = {f"{a} -> {b}": n for (a, b), n in sorted(conf.items(), key=lambda t: -t[1])}
            out[f"classes, matched by {'time' if key == 'time' else 'time and frequency'}{', without the pilot files' if without_pilot else ''}"] = res
    # ---- part 3
    b = np.array([next((int(s[4:]) for s in r.get("sets", []) if s.startswith("bat:")), -1) for r in rows]); res = {"n": {p: [int(((pl == p) & (b == v)).sum()) for v in (0, 1)] for p in PL}}
    for n in (10, 25, 50, 100):
        acc = {m: defaultdict(list) for m in X}
        for p in PL:
            te = np.flatnonzero((pl == p) & (b >= 0)); r2 = np.random.default_rng([n, 9, PL.index(p)])
            for _ in range(20):
                tr = spread(np.flatnonzero((pl != p) & (b == 1)), fr, n // 2, r2) + spread(np.flatnonzero((pl != p) & (b == 0)), fr, n - n // 2, r2)
                for m, M in X.items(): acc[m][p].append(roc_auc_score(b[te], model().fit(M[tr], b[tr]).predict_proba(M[te])[:, 1]))
        res[f"{n} labels"] = {m: {"mean": round(float(np.mean([np.mean(v) for v in d.values()])), 3), **{p: round(float(np.mean(d[p])), 3) for p in PL}} for m, d in acc.items()}
    out["bat or not"] = res
    (HERE / "results").mkdir(exist_ok=True); (HERE / "results/jambi_test.json").write_text(json.dumps(out, indent=1), encoding="utf8"); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"embed": embed_all, "score": score}[sys.argv[1]]()
