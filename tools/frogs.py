"""Test 29: frogs that no big model knows (rules: PROTOCOL_ANIMALS.md)

python tools/frogs.py embed <folder with raw_data.zip, strong_labels.zip and species.csv of AnuraSet> <folder of Perch 2.0>      -> data/windows/frogs.npz
python tools/frogs.py score [processes]      -> results/frogs.json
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


def job(a):
    warnings.filterwarnings("ignore")
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    z = job.z if hasattr(job, "z") else setattr(job, "z", {k: v for k, v in np.load(OUT).items()}) or job.z; frog, place, d = a; c = z["covered"][:, list(z["kinds"]).index(frog)]; at = z["place"] == place; r = np.random.default_rng([29, list(z["kinds"]).index(frog), d])
    here = np.unique(z["night"][at & (c > 0)]); empty = np.setdiff1d(np.unique(z["night"][at]), here); half = np.concatenate([r.permutation(n)[: len(n) // 2 + len(n) % 2] for n in (here, empty)]); first = np.isin(z["night"], half)
    y, ok = c >= .3, (c >= .3) | (c <= 0); A, T = at & first & ok, np.flatnonzero(at & ~first & ok); yt, out = y[T], []
    if not yt.any(): return out
    pos = r.permutation(np.flatnonzero(A & y)); _, one = np.unique(z["minute"][pos], return_index=True); pos = np.concatenate([pos[np.sort(one)], np.delete(pos, one)]); neg = r.permutation(np.flatnonzero(A & ~y))[:OTHER]      # first one piece from every minute, then the others
    def add(tag, k, v): ap, found = curve(v, yt); w, a_, b_ = inside(v, yt, z["minute"][T]); out.append((frog, tag, k, ap, found, w, a_, b_, yt.mean()))
    names = list(z["classes"]); own = [names.index(frog)] if frog in names else [i for i, n in enumerate(names) if n.split()[0] == frog.split()[0]]
    b = max(own, key=lambda i: curve(z["perch_label"][T, i], yt)[0]); add("Perch, its own class" if frog in names else "Perch, the best class of a relative", 0, z["perch_label"][T, b])
    for tag, X in (("Perch, taught", z["perch_E"]), ("plain spectrum, taught", z["bands_E"])):
        for k in (1, 3, 5, 10):
            if len(pos) >= k: i = np.r_[pos[:k], neg]; add(tag, k, make_pipeline(StandardScaler(), LogisticRegression(C=.05, max_iter=3000, class_weight="balanced")).fit(X[i].astype(float), y[i]).decision_function(X[T].astype(float)))
    return out


def score():
    from multiprocessing import Pool
    z = np.load(OUT); C, place, night, minute, kinds = z["covered"], z["place"], z["night"], z["minute"], [str(k) for k in z["kinds"]]; frogs = []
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


if __name__ == "__main__": {"embed": embed, "score": score}[sys.argv[1]]()
