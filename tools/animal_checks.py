"""The second look at Tests 26, 27 and 28: every number in FINDINGS.md that the scripts of the tests do not print

python tools/animal_checks.py      -> results/animal_checks.json (needs data/windows/animals.npz and next_forest.npz)
"""
import json, sys, warnings
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from other_animals import ANIMALS, ROOT
from next_forest import auc
warnings.filterwarnings("ignore")
old, new = ({k: z[k] for k in z.files} for z in (np.load(ROOT / "data/windows/animals.npz"), np.load(ROOT / "data/windows/next_forest.npz"))); ex, info = json.loads(str(old["info"])), json.loads(str(new["info"])); R = lambda x: round(float(x), 4)


def fit(X, y, w):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=.05, max_iter=3000, class_weight="balanced")).fit(X.astype(float), y, logisticregression__sample_weight=w / w.mean())


# ---- Test 26: long recordings, pieces of 5 seconds, ten examples (or k), Perch
def test26(animal, k=10, leave=(), only=None, nameless=False):
    s, folder, names, _ = ANIMALS[animal]; clips = defaultdict(list); [clips[f["kind"]].append(i) for i, f in enumerate(ex) if f["set"] == s and f["kind"] != "test" and i not in leave]; tests = [i for i, f in enumerate(ex) if f["set"] == s and f["kind"] == "test" and (only is None or f["name"].split("-")[0] in only)]
    P, y, calls = [], [], []
    for i in tests:
        M = [(a, b, (i, n)) for n, (a, b, c) in enumerate(ex[i]["marks"]) if c in names or (nameless and not c)]
        for a in range(0, int(ex[i]["seconds"]) - 4, 5):
            o = [(min(b, a + 5) - max(m, a), q) for m, b, q in M]; w = max([v for v, _ in o], default=0)
            if w >= 1 or w <= 0: P.append((i, a)); y.append(w >= 1); calls.append({q for v, q in o if v >= 1})
    y = np.array(y); at = {p: n for n, p in enumerate(P)}; f, E = old["perch_file"], old["perch_E"]; te = np.isin(f, tests); home = [at.get((int(i), int((t + 2.5) // 5) * 5), -1) for i, t in zip(f[te], old["perch_t"][te])]; home = np.array(home); out = []
    for d in range(1 if len(clips[folder]) == k else 20):
        r = np.random.default_rng([26, k, d]); pos = r.permutation(clips[folder])[:k]; neg = np.concatenate([clips["noise"]] + [r.permutation(v)[:k] for c, v in clips.items() if c not in ("noise", folder)]); tr = np.flatnonzero(np.isin(f, np.r_[pos, neg]))
        v = fit(E[tr], np.isin(f[tr], pos), 1 / np.bincount(f, minlength=len(ex))[f[tr]]).decision_function(E[te].astype(float)); q = np.full(len(P), -np.inf); np.maximum.at(q, home[home >= 0], v[home >= 0])
        o = (-q).argsort(kind="stable"); hit = y[o]; pr = hit.cumsum() / np.arange(1, len(o) + 1); ok = np.flatnonzero(pr >= .9); n = ok[-1] + 1 if len(ok) else 0; out.append(((pr * hit).sum() / hit.sum(), len(set().union(*[calls[j] for j in o[:n]])) if n else 0, hit[:n].sum() / hit.sum()))
    a = np.array(out); return {"average precision": R(a[:, 0].mean()), "worst draw": R(a[:, 0].min()), "calls found": round(float(a[:, 1].mean()), 2), "of": len(set().union(*calls)), "share of the pieces with the animal that is shown": R(a[:, 2].mean())}


same = [i for i, f in enumerate(ex) if f["set"] == "danum" and f["kind"] == "noise" and "20180214_080003" in f["name"]]; duets = {}
for f in ex:
    if f["set"] == "tangkoko" and f["kind"] == "test":
        day = duets.setdefault(f["name"].split("_")[0].split("-", 1)[1], [])
        for a, b, c in f["marks"]:
            if c == "tarsier": day.append((a, b))
def merged(marks):                                  # marks of several recorders that overlap by more than 3 seconds are one duet
    out = []
    for a, b in sorted(marks):
        if out and a < out[-1][1] - 3: out[-1][1] = max(b, out[-1][1])
        else: out.append([a, b])
    return len(out)
res = {"Test 26": {"ten examples": {a: test26(a) for a in ANIMALS}, "one example": {a: test26(a, 1) for a in ANIMALS}, "noise clips from the two hours of the test recording": [ex[i]["name"] for i in same], "without them": {a: test26(a, leave=same) for a in ANIMALS if ANIMALS[a][0] == "danum"},
                   "tarsier": {"marks": sum(map(len, duets.values())), "different duets": sum(map(merged, duets.values())), "one recorder for each morning (TPAM3, TPAM5)": test26("tarsier", only=("TPAM3", "TPAM5")), "the mark without a name counted as a duet": test26("tarsier", nameless=True)}}}

# ---- Tests 27 and 28: short clips
clip = new["clip"]; T = new["perch_E"].astype(float); name = np.array([i["name"] for i in info]); kind, rec, mal = (np.array(x) for x in ([i["kind"] for i in info], [i["recording"] for i in info], [i["forest"] == "Maliau" for i in info])); y = kind == "gibbon"; dan = ~mal; use = [i for i, e in enumerate(ex) if e["set"] == "danum" and e["kind"] != "test"]
def top(v): q = np.full(len(info), -np.inf); np.maximum.at(q, clip, v); return q
def cut(v): o = (-v[dan]).argsort(kind="stable"); ok = np.flatnonzero(y[dan][o].cumsum() / np.arange(1, len(o) + 1) >= .9); return np.sort(v[dan])[::-1][ok[-1]]
def taught(tag, X, own=()):                         # ten examples from Danum, and the clips a user has answered (they count three times)
    f = old[tag + "_file"]; tr = np.flatnonzero(np.isin(f, use)); at = np.flatnonzero(np.isin(clip, own)); w = np.r_[1 / np.bincount(f, minlength=len(ex))[f[tr]], 3 / np.bincount(clip, minlength=len(info))[clip[at]]]
    return top(fit(np.vstack([old[tag + "_E"][tr], X[at]]), np.r_[[ex[i]["kind"] == "gibbon.female" for i in f[tr]], y[clip[at]]].astype(bool), w).decision_function(X))
V = {"ten examples": taught("perch", T), "Hylobates muelleri": top(new["perch_own"][:, 1]), "Hylobates funereus": top(new["perch_own"][:, 0]), "plain spectrum": taught("bands", new["bands_E"].astype(float))}; v = V["ten examples"]; shown = v >= cut(v)
sec = np.array([float(n.rsplit("_", 1)[1][:-4]) if m else np.nan for n, m in zip(name, mal)]); near = np.array([min([abs(sec[i] - sec[j]) for j in np.flatnonzero(mal & y & (rec == rec[i]))] or [np.inf]) if mal[i] and not y[i] else np.inf for i in range(len(info))]); double, half = near == 0, (near > 0) & (near < 8)
def without(drop): w = mal & ~drop; return {"AUC": R(auc(v[w], y[w])), "fall from Danum": R(auc(v[dan], y[dan]) - auc(v[w], y[w])), "other clips shown": f"{int((shown & w & ~y).sum())} of {int((w & ~y).sum())}"}
def stretches(idx, start, end, group):              # clips of the same recording (Maliau) or the same hours (Danum, any recorder) that overlap by more than a second are one stretch
    out = np.zeros(len(info), int) - 1; n = -1
    for g in sorted(set(group[idx])):
        last = -np.inf
        for i in sorted(idx[group[idx] == g], key=lambda i: start[i]):
            if start[i] >= last - 1: n += 1; last = -np.inf
            out[i] = n; last = max(last, end[i])
    return out, n + 1
part = [n[:-4].strip("_").split("_") for n in name]; start = np.array([sec[i] if mal[i] else float(part[i][-2]) for i in range(len(info))]); end = np.array([sec[i] + 8 if mal[i] else float(part[i][-1]) for i in range(len(info))]); hours = np.array(["_".join([r.split("_")[1], r.split("_")[2][:4]]) for r in rec])      # recorders start their files a second or two apart
gm, nm = stretches(np.flatnonzero(mal & y), start, end + 1, rec); gd, nd = stretches(np.flatnonzero(dan & y), start, end, hours); r = np.random.default_rng(27); one = [np.r_[[r.choice(np.flatnonzero(gd == g)) for g in range(nd)], np.flatnonzero(dan & ~y)] for _ in range(20)]
q = sorted(set(rec[mal])); where = {a: np.flatnonzero(mal & (rec == a)) for a in q}; lead = {}
for b in ("Hylobates muelleri", "Hylobates funereus", "plain spectrum"):
    r = np.random.default_rng(5); d = []
    for _ in range(2000):
        i = np.concatenate([where[q[j]] for j in r.integers(0, len(q), len(q))])
        if y[i].any() and not y[i].all(): d.append(auc(v[i], y[i]) - auc(V[b][i], y[i]))
    lead[b] = [R(np.percentile(d, p)) for p in (2.5, 97.5)]
M = np.flatnonzero(mal); first = M[(-v[M]).argsort(kind="stable")][:50]; stamp = [ex[i]["name"][:-4].strip("_").split("_")[-4:-2] for i in use]; day, two = {a for a, _ in stamp}, {(a, b[:4]) for a, b in stamp}; same_day = np.array([d and r.split("_")[1] in day for d, r in zip(dan, rec)]); same_hours = np.array([d and (r.split("_")[1], r.split("_")[2][:4]) in two for d, r in zip(dan, rec)]); numbered = dan & np.array([not a.startswith("SWIFT") for a in rec])
res["Test 27"] = {"clips that are in both folders": name[double].tolist(), "noise clips that share half their sound with a gibbon clip": name[half].tolist(), "all of them shown": bool(shown[double | half].all()), "Maliau, all clips": without(np.zeros(len(info), bool)), "without the double clips": without(double), "without those and the half ones": without(double | half), "other clips shown, by kind": {k: f"{int((shown & mal & (kind == k)).sum())} of {int((mal & (kind == k)).sum())}" for k in ("noise", "rhinoceros hornbill")},
                  "Maliau, gibbon": {"clips": int((mal & y).sum()), "separate stretches": nm, "stretches with a clip shown": len(set(gm[mal & y & shown]))}, "Danum, gibbon": {"clips": int((dan & y).sum()), "clips that overlap one of another recorder or their own": int(sum((gd == g).sum() for g in range(nd) if (gd == g).sum() > 1)), "separate stretches": nd, "AUC with all clips": R(auc(v[dan], y[dan])), "AUC with one clip of each stretch": R(np.mean([auc(v[i], y[i]) for i in one]))},
                  "Danum without the clips that have no recorder number": {"clips": int((dan & ~numbered).sum()), "AUC": R(auc(v[numbered], y[numbered]))}, "Danum without the clips from the days of the examples": {"clips from the same days": int(same_day.sum()), "from the same two hours": int(same_hours.sum()), "AUC": R(auc(v[dan & ~same_day], y[dan & ~same_day]))}, "lead of the ten examples in Maliau, 95% over the same recordings": lead, "right among the first 50 in Maliau": {n: int(y[M[(-x[M]).argsort(kind="stable")][:50]].sum()) for n, x in V.items()} | {"a guess": round(50 * float(y[mal].mean()), 1), "different stretches among those of the ten examples": len(set(gm[[i for i in first if y[i]]])), "the wrong ones": name[[i for i in first if not y[i]]].tolist()}, "AUC of the plain spectrum in Maliau": R(auc(V["plain spectrum"][mal], y[mal]))}
rows, hit = defaultdict(list), 0
for tag, ok in (("all clips", mal), ("without the double clips", mal & ~double)):
    homes = [h for h in sorted(set(rec[ok])) if min((ok & (rec == h) & y).sum(), (ok & (rec == h) & ~y).sum()) >= 5]
    for k in (1, 3, 5):
        for d in range(50):
            r = np.random.default_rng([28, k, d]); h = homes[r.integers(len(homes))]; own = [int(i) for t in (y, ~y) for i in r.permutation(np.flatnonzero(ok & (rec == h) & t))[:k]]; w = ok & (rec != h); u = taught("perch", T, own); hit += tag == "all clips" and bool(double[own].any()); rows[tag, k].append((auc(v[w], y[w]), auc(u[w], y[w]), shown[w & ~y].mean(), (u >= cut(u))[w & ~y].mean()))
res["Test 28"] = {tag: {f"{k} answers of each kind": dict(zip(("AUC before", "AUC after", "other clips shown before", "other clips shown after"), [R(x) for x in np.mean(rows[tag, k], 0)])) for k in (1, 3, 5)} for tag in ("all clips", "without the double clips")} | {"draws (of 150) in which a double clip was answered as no gibbon": hit}
(ROOT / "results/animal_checks.json").write_text(json.dumps(res, indent=1), encoding="utf8"); print(json.dumps(res, indent=1))
