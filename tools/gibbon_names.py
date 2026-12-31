"""A fairer rival for the gibbon of Test 26: does a ready-made class find it under the name of another gibbon? Asked after the result was known.

python tools/gibbon_names.py perch|birdnet <folder with ZenodoData.zip> <folder of the model>      -> results/gibbon_names_<model>.json
"""
import csv, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from other_animals import ROOT, SR, files, measure, sound
GIBBONS = ("Hylobates", "Nomascus", "Symphalangus", "Hoolock")


def main():
    import tensorflow as tf
    which, src, folder = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]); sig = tf.saved_model.load(str(folder)).signatures["serving_default"]; sec = 5 if which == "perch" else 3
    if which == "perch": names = [l.strip() for l in open(folder / "assets/labels.csv", encoding="utf8")][1:]
    else: names = [r[2] for r in list(csv.reader(open(next(folder.parent.glob("*Labels.csv")), encoding="utf-8-sig")))[1:]]
    col = [i for i, n in enumerate(names) if n.split()[0] in GIBBONS]
    x, marks = next((sound(b), m) for s, kind, name, b, m in files(src) if kind == "test"); starts, L, t = np.arange(0, len(x) - sec * SR + 1, SR), [], time.time()
    for a in range(0, len(starts), 32):
        W = np.stack([x[s:s + sec * SR] for s in starts[a:a + 32]]).astype(np.float32)
        if which == "perch": l = sig(**{list(sig.structured_input_signature[1])[0]: tf.constant(W / np.maximum(np.abs(W).max(1, keepdims=True), 1e-6) * .25)})["label"].numpy()
        else: l = np.concatenate([sig(x=tf.constant(w[None]))["predictions"].numpy() for w in W])
        L.append(l[:, col])
        if a % 1600 == 0: print(a, len(starts), round(time.time() - t), "s", flush=True)
    L = np.concatenate(L); M = [(a, b, n) for n, (a, b, c) in enumerate(marks) if c == "female.gibbon"]; at, y, calls = [], [], []
    for a in range(0, int(len(x) / SR) - 4, 5):                                                     # the same 5-second pieces as in other_animals.py
        o = [(min(b, a + 5) - max(m, a), k) for m, b, k in M]; w = max(v for v, _ in o)
        if w >= 1 or w <= 0: at.append(a); y.append(w >= 1); calls.append({k for v, k in o if v >= 1})
    where = {a: n for n, a in enumerate(at)}; y = np.array(y); out = {"pieces": len(y), "with a female gibbon": int(y.sum())}
    def score(v):
        q = np.full(len(at), -np.inf)
        for t0, s in zip(starts / SR + sec / 2, v):
            if (n := where.get(int(t0 // 5) * 5)) is not None and s > q[n]: q[n] = s
        ap, found, wrong = measure(q, y, calls, len(x) / SR / 3600); return {"average precision": round(ap, 3), "calls found": round(found, 3), "wrong per hour": round(wrong, 2)}
    for k, c in enumerate(col): out[names[c]] = score(L[:, k])
    out["the best of all gibbon names"] = score(L.max(1)); (ROOT / f"results/gibbon_names_{which}.json").write_text(json.dumps(out, indent=1), encoding="utf8"); print(json.dumps(out, indent=1))


if __name__ == "__main__": main()
