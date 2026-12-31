"""Test 29: frogs that no big model knows (rules: PROTOCOL_ANIMALS.md)

python tools/frogs.py embed <folder with raw_data.zip, strong_labels.zip and species.csv of AnuraSet> <folder of Perch 2.0>      -> data/windows/frogs.npz
python tools/frogs.py score [processes]      -> results/frogs.json
python tools/frogs.py checks [processes]     looked at afterwards: the frog or the evening? Do the ready-made classes of its relatives help? -> results/frogs_checks.json
python tools/frogs.py answers [processes]    Test 30: a user who answers yes or no -> results/frogs_answers.json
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
    np.savez_compressed(OUT, perch_E=np.concatenate(E), perch_label=np.concatenate(L), classes=np.array([names[i] for i in col]), bands_E=np.array(B, np.float32), covered=np.array(C), kinds=np.array(kinds), place=np.array([i[0] for i in info]), night=np.array([i[1] for i in info]), minute=np.array([i[2] for i in info]), second=np.array([i[3] for i in info])); print("saved", len(info), "pieces", len(wavs), "minutes")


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


def check(a):
    """The same draws and test pieces, other teachers: pieces WITHOUT the frog from the minutes in which it calls (the evening); pieces with the frog that shares most minutes with it, but without the frog itself (its neighbour).
    And the ready-made class of a relative (same genus, never the frog's own name) that fits the ten examples best, alone and together with them (mean of the two ranks)."""
    warnings.filterwarnings("ignore"); z = check.z if hasattr(check, "z") else setattr(check, "z", load()) or check.z; frog, place, d = a; y, A, T, pos, neg, r = split(z, frog, place, d); yt, X, L, C, minute, kinds, out = y[T], z["perch_E"], z["perch_label"], z["covered"], z["minute"], list(z["kinds"]), []
    if not yt.any(): return out
    def add(tag, v, note=""): ap, found = curve(v, yt); out.append((frog, tag, note, ap, found, inside(v, yt, minute[T])[0]))
    pos = pos[:10]; v = teach(X, pos, neg, T); add("the frog", v); j = kinds.index(frog); c = C[:, j]; at = z["place"] == place
    e = r.permutation(np.flatnonzero(A & ~y & np.isin(minute, np.unique(minute[A & y]))))[:10]; mine = set(minute[at & (c > 0)]); near = max((k for k in range(len(kinds)) if k != j), key=lambda k: len(set(minute[at & (C[:, k] > 0)]) & mine)); b = r.permutation(np.flatnonzero(A & ~y & (C[:, near] >= .3)))[:10]
    for tag, p, note in (("the evening without the frog", e, ""), ("its neighbour", b, kinds[near])):
        if len(p) == 10: add(tag, teach(X, p, np.setdiff1d(neg, p), T), str(note))
    names = [str(n) for n in z["classes"]]; i = np.r_[pos, neg]; t = np.arange(len(i)) < len(pos); q = lambda x: x.argsort().argsort() / len(x); auc = lambda x: (x[t][:, None] > x[~t][None]).mean() + (x[t][:, None] == x[~t][None]).mean() / 2
    k = max((k for k, n in enumerate(names) if n.split()[0] == frog.split()[0] and n != frog), key=lambda k: auc(L[i, k])); add("a relative's class", L[T, k], names[k]); add("the frog and the relative", q(v) + q(L[T, k])); return out


def checks():
    from multiprocessing import Pool
    res = json.load(open(ROOT / "results/frogs.json", encoding="utf8")); jobs = [(f, e["place"], d) for f, e in res.items() for d in range(DRAWS)]
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as p: rows = sum(p.imap(check, jobs, chunksize=2), [])
    by, note = defaultdict(list), defaultdict(lambda: defaultdict(int)); [(by[r[0], r[1]].append(r[3:]), note[r[0], r[1]].__setitem__(r[2], note[r[0], r[1]][r[2]] + 1)) for r in rows]; out = defaultdict(dict)
    for (f, t), v in by.items(): m = np.nanmean(np.array(v, float), 0); out[f][t] = {"average precision": round(float(m[0]), 3), "pieces found": round(float(m[1]), 3), "AUC inside the minutes": round(float(m[2]), 3), **({"which": dict(note[f, t])} if list(note[f, t]) != [""] else {})}
    tags = list(dict.fromkeys(t for v in out.values() for t in v)); mean = {t: {q: round(float(np.mean([v[t][q] for v in out.values() if t in v])), 3) for q in ("average precision", "pieces found", "AUC inside the minutes")} | {"frogs": sum(t in v for v in out.values()), "works by the rule for": sum(v[t]["pieces found"] >= .5 and (min(res[f]["Perch, taught, 10 examples"]["pieces with and without it there"]) < 30 or v[t]["AUC inside the minutes"] >= .75) for f, v in out.items() if t in v)} for t in tags}
    d = np.array([v["the frog and the relative"]["pieces found"] - v["the frog"]["pieces found"] for v in out.values()]); r = np.random.default_rng(29); b = [d[r.integers(0, len(d), len(d))].mean() for _ in range(4000)]; mean["pieces found, with the relative minus without"] = {"mean": round(float(d.mean()), 3), "95% over frogs": [round(float(np.percentile(b, p)), 3) for p in (2.5, 97.5)], "better": int((d > .005).sum()), "worse": int((d < -.005).sum())}
    (ROOT / "results/frogs_checks.json").write_text(json.dumps({"means over the frogs": mean, "frogs": out}, indent=1, ensure_ascii=False), encoding="utf8"); print(json.dumps(mean, indent=1))
    for f in UNKNOWN: print(f, json.dumps(out[f]))


ROUNDS, SHOWN = 10, 10


def answering(a):
    """one draw of Test 30: a user who starts with one example and answers ten pieces per round, picked by the program or at random"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    warnings.filterwarnings("ignore"); z = answering.z if hasattr(answering, "z") else setattr(answering, "z", load()) or answering.z; frog, place, d = a; y, A, T, pos, neg, _ = split(z, frog, place, d); yt, X, out = y[T], z["perch_E"], []
    if not yt.any(): return out
    def add(tag, k, v, yes): ap, found = curve(v, yt); out.append((frog, tag, k, ap, found, inside(v, yt, z["minute"][T])[0], yes))
    add("ten examples, Test 29", 0, teach(X, pos[:10], neg, T), 10); mine = np.flatnonzero(A); XT = X[T].astype(float); XM = X[mine].astype(float)
    for way in ("picked by the program", "picked at random"):
        r = np.random.default_rng([30, list(z["kinds"]).index(frog), d]); start = np.flatnonzero(mine == pos[0])[0]; quiet = r.permutation(np.setdiff1d(np.arange(len(mine)), start))[:OTHER]; said = [start]      # quiet: 50 random pieces that count as "no" without being asked about
        for k in range(ROUNDS + 1):
            i = np.r_[said, np.setdiff1d(quiet, said)]; t = np.r_[y[mine[said]], np.zeros(len(i) - len(said), bool)]; w = np.r_[np.full(len(said), 3.0), np.ones(len(i) - len(said))]
            m = make_pipeline(StandardScaler(), LogisticRegression(C=.05, max_iter=3000, class_weight="balanced")).fit(XM[i], t, logisticregression__sample_weight=w / w.mean())
            if k * SHOWN in (0, 10, 20, 50, 100): add(way, k * SHOWN, m.decision_function(XT), int(y[mine[said]].sum()))
            if k == ROUNDS: break
            left = np.setdiff1d(np.arange(len(mine)), said)
            if way == "picked at random": new = r.permutation(left)[:SHOWN]
            else: v = m.decision_function(XM[left]); top = (-v).argsort(kind="stable")[: SHOWN // 2]; rest = np.setdiff1d(np.arange(len(left)), top); new = left[np.r_[top, rest[np.abs(v[rest]).argsort(kind="stable")[: SHOWN - SHOWN // 2]]]]
            said = [*said, *[int(n) for n in new]]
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


if __name__ == "__main__": {"embed": embed, "score": score, "checks": checks, "answers": answers}[sys.argv[1]]()
