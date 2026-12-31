"""Test 26: a handful of examples, and then another animal? (rules: PROTOCOL_ANIMALS.md)

python tools/other_animals.py embed <folder with the three Zenodo zips> <folder of BirdNET 3.0, with its Labels.csv next to it> <folder of Perch 2.0>      -> data/windows/animals.npz
python tools/other_animals.py score      -> results/other_animals.json
"""
import csv, io, json, os, sys, time, warnings, zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "data/windows/animals.npz"; SR = 32000
ANIMALS = {"gibbon": ("danum", "gibbon.female", ("female.gibbon",), "Hylobates funereus"), "helmeted hornbill": ("danum", "hornbill.helmeted", ("helmeted",), "Rhinoplax vigil"),
           "rhinoceros hornbill": ("danum", "hornbill.rhino", ("rhino",), "Buceros rhinoceros"), "tarsier": ("tangkoko", "tarsier", ("tarsier",), "Tarsius spectrumgurskyae")}


def sound(b):
    import soundfile as sf
    from scipy import signal
    x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True); x = x[:, 0]; g = int(np.gcd(sr, SR)); return x if sr == SR else signal.resample_poly(x, SR // g, sr // g).astype(np.float32)


def files(folder):
    """(set, kind, name, sound bytes, marks) of every example clip and every marked test recording"""
    names = lambda z: [n for n in z.namelist() if n.endswith((".wav", ".txt")) and not n.startswith("__MACOSX")]
    rows = lambda b: list(csv.DictReader(io.StringIO(b.decode("utf8", "replace")), delimiter="\t"))
    z = zipfile.ZipFile(folder / "ZenodoData.zip"); n = names(z); m = [(float(r["Begin Time (s)"]), float(r["End Time (s)"]), r["Call type"]) for r in rows(z.read(next(x for x in n if "Testdata" in x and x.endswith(".txt"))))]
    for x in n:
        if x.endswith(".wav"): yield ("danum", x.split("/")[2] if "Trainingdata" in x else "test", x.split("/")[-1], z.read(x), None if "Trainingdata" in x else m)
    z = zipfile.ZipFile(folder / "training_data.zip")
    for x in names(z):
        if x.endswith(".wav"): yield ("tangkoko", x.split("/")[1], x.split("/")[-1], z.read(x), None)
    z = zipfile.ZipFile(folder / "test_data.zip"); n = names(z)
    for x in n:
        if x.endswith(".wav"): stem = x.split("/")[-1][:-4]; yield ("tangkoko", "test", stem, z.read(x), [(float(r["Begin Time (s)"]), float(r["End Time (s)"]), r.get("Class") or "") for r in rows(z.read(next(t for t in n if "selection_tables" in t and stem in t)))])


def embed():
    import tensorflow as tf
    src, bn, pe = map(Path, sys.argv[2:5]); B = tf.saved_model.load(str(bn)).signatures["serving_default"]; P = tf.saved_model.load(str(pe)).signatures["serving_default"]
    BL = [r[2] for r in list(csv.reader(open(next(bn.parent.glob("*Labels.csv")), encoding="utf-8-sig")))[1:]]; PL = [l.strip() for l in open(pe / "assets/labels.csv", encoding="utf8")][1:]; own = [a[3] for a in ANIMALS.values()]
    from scipy import signal
    def bands(w):
        S = np.abs(signal.stft(w, SR, nperseg=1024, noverlap=512)[2]) ** 2; f = np.linspace(0, SR / 2, S.shape[0]); e = np.geomspace(150, 15000, 65); return np.log10(np.stack([S[(f >= a) & (f < b)].mean(0) if ((f >= a) & (f < b)).any() else S[np.abs(f - (a + b) / 2).argmin()] for a, b in zip(e[:-1], e[1:])]).mean(1) + 1e-12)
    def run(x, sec, sig, key, lab, names, peak):
        n = sec * SR; x = np.pad(x, (0, max(0, n - len(x)))); starts = np.arange(0, len(x) - n + 1, SR); E, L = [], []; col = [names.index(s) if s in names else None for s in own]
        for a in range(0, len(starts), 32):
            W = np.stack([x[s:s + n] for s in starts[a:a + 32]]).astype(np.float32)
            if peak: W = W / np.maximum(np.abs(W).max(1, keepdims=True), 1e-6) * .25
            o = sig(**{list(sig.structured_input_signature[1])[0]: tf.constant(W)}) if key != "embeddings" else None
            if o is None:                                                                         # the BirdNET file takes one window at a time
                o = [sig(x=tf.constant(w[None])) for w in W]; e = np.concatenate([q["embeddings"].numpy() for q in o]); l = np.concatenate([q["predictions"].numpy() for q in o])
            else: e, l = o[key].numpy(), o[lab].numpy()
            E.append(e.astype(np.float32)); L.append(np.stack([l[:, c] if c is not None else np.full(len(l), np.nan) for c in col], 1))
        return np.concatenate(E), np.concatenate(L), starts / SR
    R = defaultdict(list); info = []; t = time.time()
    for s, kind, name, b, marks in files(src):
        x = sound(b); i = len(info); info.append({"set": s, "kind": kind, "name": name, "seconds": len(x) / SR, "marks": marks})
        for tag, args in (("perch", (5, P, "embedding", "label", PL, True)), ("birdnet", (3, B, "embeddings", "predictions", BL, False))):
            e, l, st = run(x, *args); R[tag + "_E"].append(e); R[tag + "_own"].append(l); R[tag + "_t"].append(st); R[tag + "_file"].append(np.full(len(st), i))
        w = np.pad(x, (0, max(0, 5 * SR - len(x)))); st = np.arange(0, len(w) - 5 * SR + 1, SR); R["bands_E"].append(np.stack([bands(w[a:a + 5 * SR]) for a in st])); R["bands_t"].append(st / SR); R["bands_file"].append(np.full(len(st), i))
        if kind == "test" or i % 40 == 0: print(i, s, kind, name, round(time.time() - t), "s", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(OUT, info=json.dumps(info), **{k: np.concatenate(v) for k, v in R.items()}); print("saved")


def measure(score, y, piece_calls, hours):
    """average precision; and where 90% of the shown pieces are right: share of the calls found, wrong pieces per hour"""
    o = (-score).argsort(kind="stable"); hit = y[o]; prec = hit.cumsum() / np.arange(1, len(o) + 1); ap = float((prec * hit).sum() / hit.sum()); ok = np.flatnonzero(prec >= .9); n = ok[-1] + 1 if len(ok) else 0
    found = set().union(*[piece_calls[i] for i in o[:n]]) if n else set(); return ap, len(found) / len(set().union(*piece_calls)), float((~hit[:n]).sum() / hours)


def score():
    warnings.filterwarnings("ignore")
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    z = np.load(OUT); info = json.loads(str(z["info"])); out = {}
    for animal, (s, folder, names, species) in ANIMALS.items():
        clips = defaultdict(list); [clips[f["kind"]].append(i) for i, f in enumerate(info) if f["set"] == s and f["kind"] != "test"]; tests = [i for i, f in enumerate(info) if f["set"] == s and f["kind"] == "test"]; hours = sum(info[i]["seconds"] for i in tests) / 3600
        P, y, calls = [], [], []                                                                      # the 5-second pieces of the test recordings
        for i in tests:
            M = [(a, b, (i, n)) for n, (a, b, c) in enumerate(info[i]["marks"]) if c in names]
            for a in range(0, int(info[i]["seconds"]) - 4, 5):
                o = [(min(b, a + 5) - max(m, a), k) for m, b, k in M]; w = max([v for v, _ in o], default=0)
                if w >= 1 or w <= 0: P.append((i, a)); y.append(w >= 1); calls.append({k for v, k in o if v >= 1})
        y = np.array(y); where = {p: n for n, p in enumerate(P)}; res = {"pieces": len(y), "with the animal": int(y.sum()), "calls": len(set().union(*calls)), "hours": round(hours, 2), "chance": round(float(y.mean()), 3)}
        def pieces(tag, sec, v):
            f, t = z[tag + "_file"], z[tag + "_t"]; q = np.full(len(P), -np.inf)
            for i, a, x in zip(f, t + sec / 2, v):
                n = where.get((int(i), int(a // 5) * 5))
                if n is not None and x > q[n]: q[n] = x
            return q
        for tag, sec in (("perch", 5), ("birdnet", 3), ("bands", 5)):
            E, f = z[tag + "_E"].astype(float), z[tag + "_file"]; te = np.isin(f, tests)
            if tag != "bands" and np.isfinite(own := z[tag + "_own"][:, list(ANIMALS).index(animal)]).any(): r = measure(pieces(tag, sec, np.where(te, own, -np.inf)), y, calls, hours); res[f"{tag}, its own class"] = {"average precision": round(r[0], 3), "calls found": round(r[1], 3), "wrong per hour": round(r[2], 2)}
            for k in (1, 3, 5, 10, 30):
                if k > len(clips[folder]): continue
                got = []
                for d in range(20 if k < len(clips[folder]) else 1):
                    rng = np.random.default_rng([26, k, d]); pos = rng.permutation(clips[folder])[:k]; neg = np.concatenate([clips["noise"]] + [rng.permutation(v)[:k] for c, v in clips.items() if c not in ("noise", folder)]); tr = np.flatnonzero(np.isin(f, np.r_[pos, neg])); w = 1 / np.bincount(f, minlength=len(info))[f[tr]]
                    m = make_pipeline(StandardScaler(), LogisticRegression(C=.05, max_iter=3000, class_weight="balanced")).fit(E[tr], np.isin(f[tr], pos), logisticregression__sample_weight=w / w.mean()); v = np.full(len(f), -np.inf); v[te] = m.decision_function(E[te]); got.append(measure(pieces(tag, sec, v), y, calls, hours))
                g = np.array(got); res[f"{tag}, {k} examples"] = {"average precision": round(float(g[:, 0].mean()), 3), "worst and best draw": [round(float(g[:, 0].min()), 3), round(float(g[:, 0].max()), 3)], "calls found": round(float(g[:, 1].mean()), 3), "wrong per hour": round(float(g[:, 2].mean()), 2)}
        out[animal] = res; print(animal, json.dumps(res, indent=1), flush=True)
    (ROOT / "results/other_animals.json").write_text(json.dumps(out, indent=1), encoding="utf8")


if __name__ == "__main__": {"embed": embed, "score": score}[sys.argv[1]]()
