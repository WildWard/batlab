"""Test 27: do ten examples from one forest work in the next? (rules: PROTOCOL_ANIMALS.md)

python tools/next_forest.py embed <folder with testclips.zip and testclipsmaliau.zip> <folder of Perch 2.0>      -> data/windows/next_forest.npz
python tools/next_forest.py score      -> results/next_forest.json (needs data/windows/animals.npz of Test 26 for the examples)
python tools/next_forest.py answers    Test 28: a few answers from the new forest -> results/next_forest_answers.json
python tools/next_forest.py wrong      looked at afterwards: which clips from Maliau are shown wrongly? -> results/next_forest_wrong.json
"""
import json, sys, time, warnings, zipfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from other_animals import ROOT, SR, sound
OUT = ROOT / "data/windows/next_forest.npz"; KINDS = {"female.gibbon": "gibbon", "hornbill.helmeted": "helmeted hornbill", "hornbill.rhino": "rhinoceros hornbill", "long.argus": "argus", "noise": "noise"}


def bands(w):                                       # the plain spectrum of Test 26
    from scipy import signal
    S = np.abs(signal.stft(w, SR, nperseg=1024, noverlap=512)[2]) ** 2; f = np.linspace(0, SR / 2, S.shape[0]); e = np.geomspace(150, 15000, 65)
    return np.log10(np.stack([S[(f >= a) & (f < b)].mean(0) if ((f >= a) & (f < b)).any() else S[np.abs(f - (a + b) / 2).argmin()] for a, b in zip(e[:-1], e[1:])]).mean(1) + 1e-12)


def embed():
    import tensorflow as tf
    src, pe = Path(sys.argv[2]), Path(sys.argv[3]); P = tf.saved_model.load(str(pe)).signatures["serving_default"]; key = list(P.structured_input_signature[1])[0]; names = [l.strip() for l in open(pe / "assets/labels.csv", encoding="utf8")][1:]; own = [names.index(n) for n in ("Hylobates funereus", "Hylobates muelleri")]
    E, L, B, clip, info, W, t = [], [], [], [], [], [], time.time()
    def take():
        o = P(**{key: tf.constant(np.stack(W))}); E.append(o["embedding"].numpy().astype(np.float32)); L.append(o["label"].numpy()[:, own]); W.clear()
    for forest, z in (("Danum", "testclips.zip"), ("Maliau", "testclipsmaliau.zip")):
        z = zipfile.ZipFile(src / z)
        for n in sorted(x for x in z.namelist() if x.lower().endswith(".wav") and not x.startswith("__MACOSX") and "/._" not in x):
            x = sound(z.read(n)); x = np.pad(x, (0, max(0, 5 * SR - len(x)))); part = n.split("/")[-1].replace(n.split("/")[-2] + "_", "").replace("duet_", "").split("_")
            info.append({"forest": forest, "kind": KINDS[n.split("/")[-2]], "name": n.split("/")[-1], "recording": "_".join(part[:3])})
            for a in range(0, len(x) - 5 * SR + 1, SR):
                w = x[a:a + 5 * SR].astype(np.float32); B.append(bands(w)); W.append(w / max(np.abs(w).max(), 1e-6) * .25); clip.append(len(info) - 1)
                if len(W) == 32: take()
            if len(info) % 300 == 0: print(len(info), round(time.time() - t), "s", flush=True)
    if W: take()
    OUT.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(OUT, info=json.dumps(info), perch_E=np.concatenate(E), perch_own=np.concatenate(L), bands_E=np.array(B), clip=np.array(clip)); print("saved", len(info), len(clip))


def auc(v, y):
    from scipy.stats import rankdata
    r = rankdata(v); n = y.sum(); return float((r[y].sum() - n * (n + 1) / 2) / (n * (~y).sum()))


def score():
    warnings.filterwarnings("ignore")
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    z, old = np.load(OUT), np.load(ROOT / "data/windows/animals.npz"); info, ex = json.loads(str(z["info"])), json.loads(str(old["info"])); clip = z["clip"]
    forest, kind, rec = (np.array([i[k] for i in info]) for k in ("forest", "kind", "recording")); rng = np.random.default_rng(27)
    folders = {"gibbon": "gibbon.female", "helmeted hornbill": "hornbill.helmeted", "rhinoceros hornbill": "hornbill.rhino"}; have = {a: [i for i, f in enumerate(ex) if f["set"] == "danum" and f["kind"] == k] for a, k in {**folders, "noise": "noise"}.items()}
    def clips(v): q = np.full(len(info), -np.inf); np.maximum.at(q, clip, v); return q
    def ci(v, w, y):
        q = sorted(set(rec[w])); at = {r: np.flatnonzero(w & (rec == r)) for r in q}; out = []
        for _ in range(2000):
            i = np.concatenate([at[q[j]] for j in rng.integers(0, len(q), len(q))]); yy = y[i]
            if yy.any() and not yy.all(): out.append(auc(v[i], yy))
        return [round(float(np.percentile(out, p)), 3) for p in (2.5, 97.5)]
    def line(v, y):                                 # the cut-off in Danum at which nine of ten clips shown are right, kept in both forests
        d = forest == "Danum"; o = (-v[d]).argsort(kind="stable"); hit = y[d][o]; ok = np.flatnonzero(hit.cumsum() / np.arange(1, len(o) + 1) >= .9); cut = np.sort(v[d])[::-1][ok[-1]] if len(ok) else np.inf
        return {f: {"calls found": round(float((v[w & y] >= cut).mean()), 3), "other clips shown": round(float((v[w & ~y] >= cut).mean()), 3)} for f in ("Danum", "Maliau") if (w := forest == f)[y].sum() >= 10}
    out = {"clips": {f: {k: int(((forest == f) & (kind == k)).sum()) for k in KINDS.values()} for f in ("Danum", "Maliau")}, "recordings": {f: len(set(rec[forest == f])) for f in ("Danum", "Maliau")}}
    for a in folders:
        y = kind == a; res = {}; where = [f for f in ("Danum", "Maliau") if (y & (forest == f)).sum() >= 10]
        for tag in ("perch", "bands"):
            f = old[tag + "_file"]; X = old[tag + "_E"].astype(float); T = z[tag + "_E"].astype(float)
            for k in (1, 3, 5, 10):
                got = []
                for d in range(20 if k < 10 else 1):
                    r = np.random.default_rng([27, k, d]); pos = r.permutation(have[a])[:k]; neg = np.concatenate([have["noise"]] + [r.permutation(have[o])[:k] for o in folders if o != a]); tr = np.flatnonzero(np.isin(f, np.r_[pos, neg])); w = 1 / np.bincount(f, minlength=len(ex))[f[tr]]
                    m = make_pipeline(StandardScaler(), LogisticRegression(C=.05, max_iter=3000, class_weight="balanced")).fit(X[tr], np.isin(f[tr], pos), logisticregression__sample_weight=w / w.mean()); got.append(clips(m.decision_function(T)))
                res[f"{tag}, {k} examples"] = {p: {"AUC": round(float(np.mean(A := [auc(v[forest == p], y[forest == p]) for v in got])), 3), **({"95% over recordings": ci(got[0], forest == p, y)} if k == 10 else {"worst and best draw": [round(min(A), 3), round(max(A), 3)]})} for p in where}
                if k == 10: res[f"{tag}, {k} examples"]["cut-off set in Danum"] = line(got[0], y)
        if a == "gibbon":
            for j, n in enumerate(("Hylobates funereus", "Hylobates muelleri")): v = clips(z["perch_own"][:, j]); res[f"perch, its own class {n}"] = {p: {"AUC": round(auc(v[forest == p], y[forest == p]), 3), "95% over recordings": ci(v, forest == p, y)} for p in where} | {"cut-off set in Danum": line(v, y)}
        out[a] = res
    (ROOT / "results/next_forest.json").write_text(json.dumps(out, indent=1), encoding="utf8"); print(json.dumps(out, indent=1))


def answers():
    warnings.filterwarnings("ignore")
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    z, old = np.load(OUT), np.load(ROOT / "data/windows/animals.npz"); info, ex = json.loads(str(z["info"])), json.loads(str(old["info"])); clip = z["clip"]; T = z["perch_E"].astype(float); forest, kind, rec = (np.array([i[k] for i in info]) for k in ("forest", "kind", "recording")); y = kind == "gibbon"; dan, mal = forest == "Danum", forest == "Maliau"
    f = old["perch_file"]; danum = [i for i, e in enumerate(ex) if e["set"] == "danum" and e["kind"] != "test"]; tr = np.flatnonzero(np.isin(f, danum)); X = old["perch_E"][tr].astype(float); g = np.array([ex[i]["kind"] == "gibbon.female" for i in f[tr]]); w = 1 / np.bincount(f, minlength=len(ex))[f[tr]]
    homes = [r for r in sorted(set(rec[mal])) if min((mal & (rec == r) & y).sum(), (mal & (rec == r) & ~y).sum()) >= 5]; out = {"recordings a user could answer in": homes, "draws": 50}
    def run(own, test):
        at = np.flatnonzero(np.isin(clip, own)); m = make_pipeline(StandardScaler(), LogisticRegression(C=.05, max_iter=3000, class_weight="balanced")); W = np.r_[w, 3 / np.bincount(clip, minlength=len(info))[clip[at]]]
        m.fit(np.vstack([X, T[at]]), np.r_[g, y[clip[at]]], logisticregression__sample_weight=W / W.mean()); v = np.full(len(info), -np.inf); np.maximum.at(v, clip, m.decision_function(T))
        o = (-v[dan]).argsort(kind="stable"); ok = np.flatnonzero(y[dan][o].cumsum() / np.arange(1, len(o) + 1) >= .9); cut = np.sort(v[dan])[::-1][ok[-1]]; return auc(v[test], y[test]), (v[test & y] >= cut).mean(), (v[test & ~y] >= cut).mean()
    for k in (1, 3, 5):
        rows = []
        for d in range(50):
            r = np.random.default_rng([28, k, d]); h = homes[r.integers(len(homes))]; own = [int(i) for t in (y, ~y) for i in r.permutation(np.flatnonzero(mal & (rec == h) & t))[:k]]; test = mal & (rec != h); rows.append((*run([], test), *run(own, test)))
        a = np.array(rows); q = lambda c: {"mean": round(float(a[:, c].mean()), 3), "middle 90% of draws": [round(float(np.percentile(a[:, c], p)), 3) for p in (5, 95)]}
        out[f"{k} answers of each kind"] = {"without the answers": {"AUC": q(0), "calls found": q(1), "other clips shown": q(2)}, "with the answers": {"AUC": q(3), "calls found": q(4), "other clips shown": q(5)}}
    (ROOT / "results/next_forest_answers.json").write_text(json.dumps(out, indent=1), encoding="utf8"); print(json.dumps(out, indent=1))


def wrong():
    """The clips from Maliau without a marked gibbon call that lie above the cut-off set in Danum: how far is the next marked call, and do Perch's own classes show the same ones?"""
    warnings.filterwarnings("ignore")
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    z, old = np.load(OUT), np.load(ROOT / "data/windows/animals.npz"); info, ex = json.loads(str(z["info"])), json.loads(str(old["info"])); clip = z["clip"]; kind, rec, dan = np.array([i["kind"] for i in info]), np.array([i["recording"] for i in info]), np.array([i["forest"] == "Danum" for i in info]); y = kind == "gibbon"
    f = old["perch_file"]; danum = [i for i, e in enumerate(ex) if e["set"] == "danum" and e["kind"] != "test"]; tr = np.flatnonzero(np.isin(f, danum)); w = 1 / np.bincount(f, minlength=len(ex))[f[tr]]
    m = make_pipeline(StandardScaler(), LogisticRegression(C=.05, max_iter=3000, class_weight="balanced")).fit(old["perch_E"][tr].astype(float), [ex[i]["kind"] == "gibbon.female" for i in f[tr]], logisticregression__sample_weight=w / w.mean()); shown = {}
    for n, v in (("taught", m.decision_function(z["perch_E"].astype(float))), ("Hylobates funereus", z["perch_own"][:, 0]), ("Hylobates muelleri", z["perch_own"][:, 1])):
        q = np.full(len(info), -np.inf); np.maximum.at(q, clip, v); o = (-q[dan]).argsort(kind="stable"); ok = np.flatnonzero(y[dan][o].cumsum() / np.arange(1, len(o) + 1) >= .9); shown[n] = q >= np.sort(q[dan])[::-1][ok[-1]]
    second = np.array([0 if d else float(i["name"].rsplit("_", 1)[1][:-4]) for i, d in zip(info, dan)]); other = np.flatnonzero(~dan & ~y); far = np.array([min([abs(second[i] - second[j]) for j in np.flatnonzero(~dan & y & (rec == rec[i]))] or [np.inf]) for i in other]); s = shown["taught"][other]
    out = {"clips without a marked call": len(other), "shown": {n: int(v[other].sum()) for n, v in shown.items()}, "shown by all three": int(np.all([v[other] for v in shown.values()], 0).sum()), "up to 2 minutes from a marked call": {"clips": int((far <= 120).sum()), "shown": int(s[far <= 120].sum())}, "farther away, or in a recording without one": {"clips": int((far > 120).sum()), "shown": int(s[far > 120].sum())}}
    n, forest = np.bincount(clip, minlength=len(info)).astype(float), np.where(dan, "Danum", "Maliau"); out["AUC of the length of a clip alone"] = {f"{a}, {p}": round(auc(n[forest == p], (kind == a)[forest == p]), 2) for p in ("Danum", "Maliau") for a in ("gibbon", "helmeted hornbill", "rhinoceros hornbill") if ((kind == a) & (forest == p)).sum() >= 10}
    (ROOT / "results/next_forest_wrong.json").write_text(json.dumps(out, indent=1), encoding="utf8"); print(json.dumps(out, indent=1))


if __name__ == "__main__": {"embed": embed, "score": score, "answers": answers, "wrong": wrong}[sys.argv[1]]()
