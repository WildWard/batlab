"""Test 29: frogs that no big model knows (rules: PROTOCOL_ANIMALS.md)

python tools/frogs.py embed <folder with raw_data.zip, strong_labels.zip and species.csv of AnuraSet> <folder of Perch 2.0>      -> data/windows/frogs.npz
python tools/frogs.py score [processes]      -> results/frogs.json
python tools/frogs.py checks [processes] [folder with strong_labels.zip and species.csv]     looked at afterwards: the frog or the evening, relatives, rarity, faint calls -> results/frogs_checks.json
python tools/frogs.py answers [processes]    Test 30: a user who answers yes or no -> results/frogs_answers.json
python tools/frogs.py reasons [processes]    looked at afterwards: why does asking not help for common frogs? -> results/frogs_reasons.json
"""
import csv, json, sys, time, warnings, zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from other_animals import ROOT, SR, sound
from next_forest import bands
OUT = ROOT / "data/windows/frogs.npz"; UNKNOWN = ("Boana leptolineata", "Elachistocleis matogrosso", "Physalaemus marmoratus"); DRAWS, OTHER = 20, 50


def embed():
    import tensorflow as tf
    src, pe = Path(sys.argv[2]), Path(sys.argv[3]); P = tf.saved_model.load(str(pe)).signatures["serving_default"]; key = list(P.structured_input_signature[1])[0]; names = [l.strip() for l in open(pe / "assets/labels.csv", encoding="utf8")][1:]
    code = {r["CODE"].strip(): r["SPECIES"].strip() for r in csv.DictReader(open(src / "species.csv", encoding="utf8"))}; genera = {s.split()[0] for s in code.values()}; col = [i for i, n in enumerate(names) if n.split()[0] in genera]
    marks, z = defaultdict(list), zipfile.ZipFile(src / "strong_labels.zip")
    for n in z.namelist():
        if n.endswith(".txt") and "__MACOSX" not in n:
            for l in z.read(n).decode("utf8", "replace").split("\n"):
                p = l.split("\t")
                if len(p) > 2: marks[n.split("/")[-1][:-4]].append((float(p[0]), float(p[1]), code[p[2].strip().rsplit("_", 1)[0]]))
    kinds = sorted(set(code.values())); E, L, B, C, info, W, t = [], [], [], [], [], [], time.time()
    def take():
        o = P(**{key: tf.constant(np.stack(W))}); E.append(o["embedding"].numpy().astype(np.float32)); L.append(o["label"].numpy()[:, col].astype(np.float32)); W.clear()
    z = zipfile.ZipFile(src / "raw_data.zip"); wavs = sorted(n for n in z.namelist() if n.lower().endswith(".wav") and "__MACOSX" not in n and "/._" not in n)
    for k, n in enumerate(wavs):
        x = sound(z.read(n)); f = n.split("/")[-1][:-4]; x = np.pad(x, (0, max(0, 60 * SR - len(x))))[: 60 * SR]
        for a in range(0, 60, 5):
            w = x[a * SR:(a + 5) * SR].astype(np.float32); B.append(bands(w)); W.append(w / max(np.abs(w).max(), 1e-6) * .25); c = np.zeros(len(kinds), np.float32)
            for m, b, s in marks.get(f, []): c[kinds.index(s)] += max(0.0, min(b, a + 5) - max(m, a))
            C.append(c); info.append((n.split("/")[-2], f.split("_")[1], f, a))
            if len(W) == 32: take()
        if k % 100 == 0: print(k, len(wavs), round(time.time() - t), "s", flush=True)
    if W: take()
    OUT.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(OUT, perch_E=np.concatenate(E), perch_label=np.concatenate(L), classes=np.array([names[i] for i in col]), bands_E=np.array(B, np.float32), covered=np.array(C), kinds=np.array(kinds), place=np.array([i[0] for i in info]), night=np.array([i[1] for i in info]), minute=np.array([i[2] for i in info]), second=np.array([i[3] for i in info])); print("saved", len(info), "pieces", len(wavs), "minutes")


def load():
    """The numbers; a night runs from noon to noon. (The first run took the date in the file name, which cuts every night in two at midnight.)"""
    from datetime import datetime, timedelta
    z = {k: v for k, v in np.load(OUT).items()}; real = {m: (datetime.strptime("_".join(m.split("_")[1:3]), "%Y%m%d_%H%M%S") - timedelta(hours=12)).strftime("%Y%m%d") for m in set(z["minute"].tolist())}; z["night"] = np.array([real[m] for m in z["minute"].tolist()]); return z


def curve(v, y):
    o = (-v).argsort(kind="stable"); hit = y[o]; prec = hit.cumsum() / np.arange(1, len(o) + 1); ok = np.flatnonzero(prec >= .8); n = ok[-1] + 1 if len(ok) else 0
    return float((prec * hit).sum() / hit.sum()), float(hit[:n].sum() / hit.sum())


def inside(v, y, minute):
    """AUC of pieces with the frog against pieces without it from the same minute, over all such pairs; and how many pieces of both kinds"""
    good = pairs = a = b = 0
    for m in np.unique(minute[y]):
        p, q = v[(minute == m) & y], v[(minute == m) & ~y]
        if len(q): d = p[:, None] - q[None]; good += (d > 0).sum() + .5 * (d == 0).sum(); pairs += d.size; a += len(p); b += len(q)
    return (good / pairs if pairs else np.nan), a, b


def split(z, frog, place, d):
    """one draw: the pieces to teach with (with the frog first, one from every minute, then the others) and the pieces of the other nights to test on"""
    j = list(z["kinds"]).index(frog); c = z["covered"][:, j]; at = z["place"] == place; r = np.random.default_rng([29, j, d])
    here = np.unique(z["night"][at & (c > 0)]); empty = np.setdiff1d(np.unique(z["night"][at]), here); half = np.concatenate([r.permutation(n)[: len(n) // 2 + len(n) % 2] for n in (here, empty)]); first = np.isin(z["night"], half)
    y, ok = c >= .3, (c >= .3) | (c <= 0); A, T = at & first & ok, np.flatnonzero(at & ~first & ok)
    pos = r.permutation(np.flatnonzero(A & y)); _, one = np.unique(z["minute"][pos], return_index=True); pos = np.concatenate([pos[np.sort(one)], np.delete(pos, one)]); return y, A, T, pos, r.permutation(np.flatnonzero(A & ~y))[:OTHER], r


def teach(X, pos, neg, T):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    i = np.r_[pos, neg]; return make_pipeline(StandardScaler(), LogisticRegression(C=.05, max_iter=3000, class_weight="balanced")).fit(X[i].astype(float), np.arange(len(i)) < len(pos)).decision_function(X[T].astype(float))


def job(a):
    warnings.filterwarnings("ignore"); z = job.z if hasattr(job, "z") else setattr(job, "z", load()) or job.z; frog, place, d = a; y, A, T, pos, neg, _ = split(z, frog, place, d); yt, out = y[T], []
    if not yt.any(): return out
    def add(tag, k, v): ap, found = curve(v, yt); w, a_, b_ = inside(v, yt, z["minute"][T]); out.append((frog, tag, k, ap, found, w, a_, b_, yt.mean()))
    names = list(z["classes"]); own = [names.index(frog)] if frog in names else [i for i, n in enumerate(names) if n.split()[0] == frog.split()[0]]
    b = max(own, key=lambda i: curve(z["perch_label"][T, i], yt)[0]); add("Perch, its own class" if frog in names else "Perch, the best class of a relative", 0, z["perch_label"][T, b])
    for tag, X in (("Perch, taught", z["perch_E"]), ("plain spectrum, taught", z["bands_E"])):
        for k in (1, 3, 5, 10):
            if len(pos) >= k: add(tag, k, teach(X, pos[:k], neg, T))
    return out


def score():
    from multiprocessing import Pool
    z = load(); C, place, night, minute, kinds = z["covered"], z["place"], z["night"], z["minute"], [str(k) for k in z["kinds"]]; frogs = []
    for j, k in enumerate(kinds):
        s = max(np.unique(place), key=lambda p: len(np.unique(minute[(place == p) & (C[:, j] > 0)]))); w = (place == s) & (C[:, j] > 0)
        if len(np.unique(minute[w])) >= 15 and len(np.unique(night[w])) >= 4: frogs.append((k, str(s), len(np.unique(minute[w])), len(np.unique(night[w])), int((C[w, j] >= .3).sum())))
    jobs = [(k, s, d) for k, s, *_ in frogs for d in range(DRAWS)]
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as p: rows = sum(p.imap_unordered(job, jobs, chunksize=2), [])
    by = defaultdict(list); [by[r[0], r[1], r[2]].append(r[3:]) for r in rows]; out = {}
    for k, s, m, n, pieces in frogs:
        e = {"place": s, "minutes": m, "nights": n, "pieces with it": pieces, "in Perch's list": k not in UNKNOWN}
        for (f, tag, q), v in by.items():
            if f == k: a = np.array(v, float); e[tag + (f", {q} examples" if q else "")] = {"average precision": round(float(a[:, 0].mean()), 3), "pieces found": round(float(a[:, 1].mean()), 3), "AUC inside the minutes": round(float(np.nanmean(a[:, 2])), 3) if np.isfinite(a[:, 2]).any() else None, "pieces with and without it there": [round(float(a[:, 3].mean())), round(float(a[:, 4].mean()))], "chance": round(float(a[:, 5].mean()), 3)}
        t = e["Perch, taught, 10 examples"]; w = t["pieces with and without it there"]; e["works"] = bool(t["pieces found"] >= .5 and (min(w) < 30 or t["AUC inside the minutes"] >= .75)); out[k] = e
    (ROOT / "results/frogs.json").write_text(json.dumps(out, indent=1), encoding="utf8")
    for k, e in sorted(out.items(), key=lambda q: q[1]["in Perch's list"]): t = e["Perch, taught, 10 examples"]; o = next(v for q, v in e.items() if q.startswith("Perch, ") and "taught" not in q); b = e["plain spectrum, taught, 10 examples"]; print(f"{'  ' if e[chr(105)+chr(110)+' Perch'+chr(39)+'s list'] else '**'} {k:30s} {e['minutes']:4d} min {e['nights']:3d} nights | taught {t['average precision']:.2f} found {t['pieces found']:.2f} inside {t['AUC inside the minutes']} {t['pieces with and without it there']} | ready-made {o['average precision']:.2f} | spectrum {b['average precision']:.2f} | chance {t['chance']:.2f} | works {e['works']}")
    print(sum(e["works"] for e in out.values()), "of", len(out))


def equal(v, y, share=.2):
    """what would be found if the frog were in 20% of the pieces: the same scores, the pieces with and without it weighted, cut where 8 of 10 shown are right"""
    o = (-v).argsort(kind="stable"); hit = y[o]; a, b = hit.cumsum() / hit.sum() * share, (~hit).cumsum() / (~hit).sum() * (1 - share); ok = np.flatnonzero(a / (a + b) >= .8); return float(hit[: ok[-1] + 1].sum() / hit.sum()) if len(ok) else 0.0


def own_line(v, y): return float((v[y] > 0).mean()), float(y[v > 0].mean()) if (v > 0).any() else np.nan      # what a user gets without knowing the marks: everything above the program's own line between yes and no


def check(a):
    """The same draws and test pieces, other teachers: pieces WITHOUT the frog from the minutes in which it calls (the evening); pieces with the frog that shares most minutes with it, but without the frog itself (its neighbour).
    And the ready-made class of a relative (same genus, never the frog's own name) that fits the ten examples best, alone and together with them (mean of the two ranks)."""
    warnings.filterwarnings("ignore"); z = check.z if hasattr(check, "z") else setattr(check, "z", load()) or check.z; frog, place, d = a; y, A, T, pos, neg, r = split(z, frog, place, d); yt, X, L, C, minute, kinds, out = y[T], z["perch_E"], z["perch_label"], z["covered"], z["minute"], list(z["kinds"]), []
    if not yt.any(): return out
    def add(tag, v, note="", line=False): ap, found = curve(v, yt); clear = ~yt | (z["clear"][T, j] >= .3); out.append((frog, tag, note, ap, found, inside(v, yt, minute[T])[0], equal(v, yt), *(own_line(v, yt) if line else (np.nan, np.nan)), curve(v[clear], yt[clear])[1] if yt[clear].any() else np.nan))
    pos = pos[:10]; v = teach(X, pos, neg, T); j = kinds.index(frog); add("the frog", v, line=True); c = C[:, j]; at = z["place"] == place
    e = r.permutation(np.flatnonzero(A & ~y & np.isin(minute, np.unique(minute[A & y]))))[:10]; mine = set(minute[at & (c > 0)]); near = max((k for k in range(len(kinds)) if k != j), key=lambda k: len(set(minute[at & (C[:, k] > 0)]) & mine)); b = r.permutation(np.flatnonzero(A & ~y & (C[:, near] >= .3)))[:10]
    for tag, p, note in (("the evening without the frog", e, ""), ("its neighbour", b, kinds[near])):
        if len(p) == 10: add(tag, teach(X, p, np.setdiff1d(neg, p), T), str(note))
    names = [str(n) for n in z["classes"]]; i = np.r_[pos, neg]; t = np.arange(len(i)) < len(pos); q = lambda x: x.argsort().argsort() / len(x); auc = lambda x: (x[t][:, None] > x[~t][None]).mean() + (x[t][:, None] == x[~t][None]).mean() / 2
    k = max((k for k, n in enumerate(names) if n.split()[0] == frog.split()[0] and n != frog), key=lambda k: auc(L[i, k])); add("a relative's class", L[T, k], names[k]); add("the frog and the relative", q(v) + q(L[T, k]))
    if frog in names: add("its own class", L[T, names.index(frog)])
    if frog == "Elachistocleis matogrosso": add("the class of its present name, E. bicolor", L[T, names.index("Elachistocleis bicolor")])
    h = r.permutation(np.flatnonzero(A & ~y & np.isin(minute, np.unique(minute[A & y]))))[: OTHER // 2]; add("the frog, half of the counter-examples from its own minutes", teach(X, pos, np.r_[h, np.setdiff1d(neg, h)[: OTHER - len(h)]], T)); return out


def clear_marks(z, src):
    """seconds of every piece that marks of medium or high quality cover (the makers' third grade is "low", a faint call)"""
    code = {r["CODE"].strip(): r["SPECIES"].strip() for r in csv.DictReader(open(src / "species.csv", encoding="utf8"))}; at = {k: n for n, k in enumerate(z["kinds"])}; where = {(m, int(a)): n for n, (m, a) in enumerate(zip(z["minute"].tolist(), z["second"].tolist()))}; out = np.zeros_like(z["covered"]); y = zipfile.ZipFile(src / "strong_labels.zip")
    for n in y.namelist():
        if n.endswith(".txt") and "__MACOSX" not in n:
            for l in y.read(n).decode("utf8", "replace").split("\n"):
                p = l.split("\t")
                if len(p) > 2 and p[2].strip().rsplit("_", 1)[1] in ("M", "H"):
                    for a in range(0, 60, 5):
                        i = where.get((n.split("/")[-1][:-4], a))
                        if i is not None: out[i, at[code[p[2].strip().rsplit("_", 1)[0]]]] += max(0.0, min(float(p[1]), a + 5) - max(float(p[0]), a))
    return out


def checks():
    from multiprocessing import Pool
    res = json.load(open(ROOT / "results/frogs.json", encoding="utf8")); jobs = [(f, e["place"], d) for f, e in res.items() for d in range(DRAWS)]; z = load(); z["clear"] = clear_marks(z, Path(sys.argv[3])) if len(sys.argv) > 3 else z["covered"]; check.z = z
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as p: rows = sum(p.imap(check, jobs, chunksize=2), [])
    by, note = defaultdict(list), defaultdict(lambda: defaultdict(int)); [(by[r[0], r[1]].append(r[3:]), note[r[0], r[1]].__setitem__(r[2], note[r[0], r[1]][r[2]] + 1)) for r in rows]; out = defaultdict(dict)
    for (f, t), v in by.items():
        v = np.array(v, float); m = [float(np.nanmean(q)) if np.isfinite(q).any() else None for q in v.T]; out[f][t] = {"average precision": round(m[0], 3), "pieces found": round(m[1], 3), "AUC inside the minutes": round(m[2], 3), "pieces found if it were in 20% of the pieces": round(m[3], 3), **({"which": dict(note[f, t])} if list(note[f, t]) != [""] else {})}
        if t == "the frog": w = (z["place"] == res[f]["place"]) & (z["covered"][:, list(z["kinds"]).index(f)] >= .3); out[f][t] |= {"pieces found, lowest and highest draw": [round(float(v[:, 1].min()), 3), round(float(v[:, 1].max()), 3)], "draws that reach half": int((v[:, 1] >= .5).sum()), "at the program's own line: found, right among those shown": [round(m[4], 3), round(m[5], 3)], "pieces with it": int(w.sum()), "of these with a clear call": int((z["clear"][w, list(z["kinds"]).index(f)] >= .3).sum()), "pieces found, faint ones left out": round(m[6], 3) if m[6] is not None else None}
    tags = list(dict.fromkeys(t for v in out.values() for t in v)); mean = {t: {q: round(float(np.mean([v[t][q] for v in out.values() if t in v])), 3) for q in ("average precision", "pieces found", "AUC inside the minutes")} | {"frogs": sum(t in v for v in out.values()), "works by the rule for": sum(v[t]["pieces found"] >= .5 and (min(res[f]["Perch, taught, 10 examples"]["pieces with and without it there"]) < 30 or v[t]["AUC inside the minutes"] >= .75) for f, v in out.items() if t in v)} for t in tags}
    d = np.array([v["the frog and the relative"]["pieces found"] - v["the frog"]["pieces found"] for v in out.values()]); r = np.random.default_rng(29); b = [d[r.integers(0, len(d), len(d))].mean() for _ in range(4000)]; mean["pieces found, with the relative minus without"] = {"mean": round(float(d.mean()), 3), "95% over frogs": [round(float(np.percentile(b, p)), 3) for p in (2.5, 97.5)], "better": int((d > .005).sum()), "worse": int((d < -.005).sum())}
    c = {f: res[f]["Perch, taught, 10 examples"]["chance"] for f in out}; from scipy.stats import spearmanr; mean["how common a frog is against the pieces found, rank correlation"] = round(float(spearmanr([c[f] for f in out], [out[f]["the frog"]["pieces found"] for f in out])[0]), 2); E = "pieces found if it were in 20% of the pieces"; mean["if every frog were in 20% of the pieces, half of the pieces are found for"] = {"of the 26 in Perch's list": sum(v["the frog"][E] >= .5 for f, v in out.items() if f not in UNKNOWN), "of the other 3": sum(out[f]["the frog"][E] >= .5 for f in UNKNOWN)}; mean["at the program's own line, found and right among those shown"] = [round(float(np.mean([v["the frog"]["at the program's own line: found, right among those shown"][q] for v in out.values()])), 3) for q in (0, 1)]
    (ROOT / "results/frogs_checks.json").write_text(json.dumps({"means over the frogs": mean, "frogs": out}, indent=1, ensure_ascii=False), encoding="utf8"); print(json.dumps(mean, indent=1))
    for f in UNKNOWN: print(f, json.dumps(out[f]))


ROUNDS, SHOWN = 10, 10


def asking(X, y, start, quiet, way, r, stops):
    """The user starts with one example (or a list of them) and answers ten pieces per round; quiet: pieces that count as "no" without being asked about. Gives the program after each number of answers in stops."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    said = [start] if isinstance(start, int) else list(start)
    for k in range(max(stops) // SHOWN + 1):
        i = np.r_[said, np.setdiff1d(quiet, said)].astype(int); t = np.r_[y[said], np.zeros(len(i) - len(said), bool)]; w = np.r_[np.full(len(said), 3.0), np.ones(len(i) - len(said))]
        m = make_pipeline(StandardScaler(), LogisticRegression(C=.05, max_iter=3000, class_weight="balanced")).fit(X[i], t, logisticregression__sample_weight=w / w.mean())
        if k * SHOWN in stops: yield k * SHOWN, m, int(y[said].sum()), len(np.intersect1d(quiet, said))
        if k * SHOWN == max(stops): return
        left = np.setdiff1d(np.arange(len(y)), said)
        if way == "picked at random": new = r.permutation(left)[:SHOWN]
        else:
            v = m.decision_function(X[left]); best = SHOWN if way == "the best ten" else 0 if way == "the ten closest to the line" else SHOWN // 2
            top = (-v).argsort(kind="stable")[:best]; rest = np.setdiff1d(np.arange(len(left)), top); new = left[np.r_[top, rest[np.abs(v[rest]).argsort(kind="stable")[: SHOWN - best]]]]
        said = [*said, *[int(n) for n in new]]


def answering(a):
    """one draw of Test 30, picked by the program (the five best and the five closest to the line) or at random"""
    warnings.filterwarnings("ignore"); z = answering.z if hasattr(answering, "z") else setattr(answering, "z", load()) or answering.z; frog, place, d = a; y, A, T, pos, neg, _ = split(z, frog, place, d); yt, X, out = y[T], z["perch_E"], []
    if not yt.any(): return out
    def add(tag, k, v, yes): ap, found = curve(v, yt); out.append((frog, tag, k, ap, found, inside(v, yt, z["minute"][T])[0], yes))
    add("ten examples, Test 29", 0, teach(X, pos[:10], neg, T), 10); mine = np.flatnonzero(A); XT = X[T].astype(float); XM = X[mine].astype(float); start = int(np.flatnonzero(mine == pos[0])[0])
    for way in ("picked by the program", "picked at random"):
        r = np.random.default_rng([30, list(z["kinds"]).index(frog), d]); quiet = r.permutation(np.setdiff1d(np.arange(len(mine)), start))[:OTHER]
        for k, m, yes, _ in asking(XM, y[mine], start, quiet, way, r, (0, 10, 20, 50, 100)): add(way, k, m.decision_function(XT), yes)
    return out


def answers():
    from multiprocessing import Pool
    res = json.load(open(ROOT / "results/frogs.json", encoding="utf8")); jobs = [(f, e["place"], d) for f, e in res.items() for d in range(DRAWS)]
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as p: rows = sum(p.imap(answering, jobs, chunksize=1), [])
    by, out = defaultdict(list), {f: {"in Perch's list": e["in Perch's list"]} for f, e in res.items()}; [by[r[:3]].append(r[3:]) for r in rows]
    for (f, t, k), v in by.items():
        m = np.nanmean(np.array(v, float), 0); w = res[f]["Perch, taught, 10 examples"]["pieces with and without it there"]; out[f][t + (f", {k} answers" if t.startswith("picked") else "")] = {"average precision": round(float(m[0]), 3), "pieces found": round(float(m[1]), 3), "AUC inside the minutes": round(float(m[2]), 3), "pieces with the frog among them": round(float(m[3]), 1), "passes": bool(m[1] >= .5 and (min(w) < 30 or m[2] >= .75))}
    tags = [t for t in next(iter(out.values())) if t != "in Perch's list"]; total = {t: {"pieces found": round(float(np.mean([v[t]["pieces found"] for v in out.values()])), 3), "average precision": round(float(np.mean([v[t]["average precision"] for v in out.values()])), 3), "pass, of the 26 known": sum(v[t]["passes"] for f, v in out.items() if f not in UNKNOWN), "pass, of the 3 unknown": sum(out[f][t]["passes"] for f in UNKNOWN)} for t in tags}; r = np.random.default_rng(30)
    for k in (10, 20, 50, 100): d = np.array([v[f"picked by the program, {k} answers"]["pieces found"] - v[f"picked at random, {k} answers"]["pieces found"] for v in out.values()]); b = [d[r.integers(0, len(d), len(d))].mean() for _ in range(4000)]; total[f"gain in pieces found over random, {k} answers"] = {"mean": round(float(d.mean()), 3), "95% over frogs": [round(float(np.percentile(b, p)), 3) for p in (2.5, 97.5)]}
    (ROOT / "results/frogs_answers.json").write_text(json.dumps({"all 29 frogs": total, "frogs": out}, indent=1), encoding="utf8"); print(json.dumps(total, indent=1)); [print(f, json.dumps(out[f])) for f in UNKNOWN]


def reason(a):
    """after 50 answers, the same draws: what do the 50 pieces do that count as "no" without being asked about, and does the way of picking matter?"""
    warnings.filterwarnings("ignore"); z = reason.z if hasattr(reason, "z") else setattr(reason, "z", load()) or reason.z; frog, place, d = a; y, A, T, pos, neg, _ = split(z, frog, place, d); yt, X, out = y[T], z["perch_E"], []
    if not yt.any(): return out
    mine = np.flatnonzero(A); XT = X[T].astype(float); XM = X[mine].astype(float); ym = y[mine]; start = int(np.flatnonzero(mine == pos[0])[0]); sure = np.flatnonzero(np.isin(mine, neg))
    def add(tag, v, yes=0, wrong=0, asked=0): ap, found = curve(v, yt); out.append((frog, tag, found, inside(v, yt, z["minute"][T])[0], *own_line(v, yt), yes, wrong, asked))
    for name, ways in (("as in the rules", ("picked by the program", "picked at random", "the ten closest to the line", "the best ten")), ("wrong ones left out", ("picked by the program", "picked at random")), ("50 sure ones instead", ("picked by the program", "picked at random"))):
        for way in ways:
            r = np.random.default_rng([30, list(z["kinds"]).index(frog), d]); quiet = r.permutation(np.setdiff1d(np.arange(len(mine)), start))[:OTHER]; wrong = int(ym[quiet].sum()); q = {"as in the rules": quiet, "wrong ones left out": quiet[~ym[quiet]], "50 sure ones instead": sure}[name]
            for k, m, yes, asked in asking(XM, ym, start, q, way, r, (50,)): add(f"{name}: {way}", m.decision_function(XT), yes - 1, wrong, asked)
    for way in ("picked by the program", "picked at random"):
        r = np.random.default_rng([30, list(z["kinds"]).index(frog), d]); quiet = r.permutation(np.setdiff1d(np.arange(len(mine)), start))[:OTHER]; first = [int(i) for i in np.flatnonzero(np.isin(mine, pos[:10]))]
        for k, m, yes, asked in asking(XM, ym, first, np.setdiff1d(quiet, first), way, r, (50,)): add(f"ten examples first: {way}", m.decision_function(XT), yes - len(first), int(ym[quiet].sum()), asked)
    add("ten examples, with the unasked pieces of the rules", teach(X, pos[:10], np.setdiff1d(mine[quiet], pos[:10]), T)); add("ten examples, 50 sure ones (Test 29)", teach(X, pos[:10], neg, T)); return out


def reasons():
    from multiprocessing import Pool
    res = json.load(open(ROOT / "results/frogs.json", encoding="utf8")); jobs = [(f, e["place"], d) for f, e in res.items() for d in range(DRAWS)]
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as p: rows = sum(p.imap(reason, jobs, chunksize=1), [])
    by = defaultdict(list); [by[r[0], r[1]].append(r[2:]) for r in rows]; per = {k: np.nanmean(np.array(v, float), 0) for k, v in by.items()}; tags = list(dict.fromkeys(t for _, t in per)); rare = sorted(res, key=lambda f: res[f]["Perch, taught, 10 examples"]["chance"])[:10]; groups = {"all 29 frogs": list(res), "the ten rarest": rare, "the other 19": [f for f in res if f not in rare]}
    names = ("pieces found", "AUC inside the minutes", "found at its own line", "right among those shown there", "yes among the 50 answers", "of the 50 unasked pieces that hold the frog", "of the unasked pieces asked about later"); out = {g: {t: {n: round(float(np.nanmean([per[f, t][q] for f in fs])), 3) for q, n in enumerate(names)} for t in tags} for g, fs in groups.items()}; r = np.random.default_rng(30)
    def gain(fs, a, b): d = np.array([per[f, a][0] - per[f, b][0] for f in fs]); s = [d[r.integers(0, len(d), len(d))].mean() for _ in range(4000)]; return {"mean": round(float(d.mean()), 3), "95% over frogs": [round(float(np.percentile(s, p)), 3) for p in (2.5, 97.5)]}
    for g, fs in groups.items(): out[g]["gain of the program over random pieces"] = {n: gain(fs, f"{n}: picked by the program", f"{n}: picked at random") for n in ("as in the rules", "wrong ones left out", "50 sure ones instead", "ten examples first")}; out[g]["gain of ten examples first over one example, picked by the program"] = gain(fs, "ten examples first: picked by the program", "as in the rules: picked by the program"); out[g]["gain of the ten closest to the line over the mix"] = gain(fs, "as in the rules: the ten closest to the line", "as in the rules: picked by the program")
    c = {f: res[f]["Perch, taught, 10 examples"]["chance"] for f in res}; d = {f: per[f, "as in the rules: picked by the program"][0] - per[f, "as in the rules: picked at random"][0] for f in res}; from scipy.stats import spearmanr
    out["how common a frog is against the gain of the program over random pieces"] = {"rank correlation": round(float(spearmanr([c[f] for f in res], [d[f] for f in res])[0]), 2), "frogs in up to 12% of the pieces": sum(v <= .12 for v in c.values()), "of these better with the program": int(sum(d[f] > 0 for f in res if c[f] <= .12)), "more common frogs": sum(v > .12 for v in c.values()), "of the more common ones better with the program": int(sum(d[f] > 0 for f in res if c[f] > .12))}
    (ROOT / "results/frogs_reasons.json").write_text(json.dumps(out, indent=1), encoding="utf8"); print(json.dumps(out, indent=1))


if __name__ == "__main__": {"embed": embed, "score": score, "checks": checks, "answers": answers, "reasons": reasons}[sys.argv[1]]()
