"""Test 18: Tests 4 and 6 again, without their two mistakes.

Test 4 said it used the same amount of data for one and for four sites. It did not: where a species had too few recordings at one site,
it simply trained on fewer of them. Test 6 split "unseen sites" by the text of the locality name, but many names lie next to each other.

python tools/retest_sites.py embed    one Perch vector per recording of the 49-species set (mean of its 5 loudest windows)
python tools/retest_sites.py measure  the calls of the same recordings, measured the way WildWard Listen does
python tools/retest_sites.py score    results/retest_sites.json
python tools/retest_sites.py one_at_a_time    results/retest_sites_one_at_a_time.json (asked for by a reviewer on 30 December)
"""
import glob, json, sys, time, warnings
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
D, OUT = ROOT / "data/dataset/SEA_full", ROOT / "data/windows/SEA_full_recordings.npz"
sys.path[:0] = [str(ROOT / "tools"), str(ROOT.parent / "wildward-listen")]


def embed_all():
    from listen import embed
    from prepare_windows import call_windows, load
    man = [m for m in json.loads((D / "manifest.json").read_text(encoding="utf8")) if (D / m["file"]).exists()]
    E, ids, t = [], [], time.time()
    for n, m in enumerate(man, 1):
        w = call_windows(load(D / m["file"], m.get("samplerate_khz", "")), 5)
        if w:
            E.append(embed.embed(w).mean(axis=0)); ids.append(m["uid"])
        if n % 25 == 0: print(f"{n}/{len(man)} {time.time() - t:.0f} s", flush=True)
    OUT.parent.mkdir(exist_ok=True); np.savez_compressed(OUT, E=np.array(E), uid=np.array(ids)); print("saved", len(ids))


def measure_all():
    from listen import calls
    from prepare_windows import load
    man = {m["uid"]: m for m in json.loads((D / "manifest.json").read_text(encoding="utf8"))}; F = []
    uid = np.load(OUT)["uid"]
    for n, u in enumerate(uid, 1):
        F.append(calls.feature_vector(calls.summarise(calls.measure_calls(load(D / man[u]["file"], man[u].get("samplerate_khz", "")))) or {}))
        if n % 100 == 0: print(f"{n}/{len(uid)}", flush=True)
    np.savez_compressed(OUT.with_name("SEA_full_measured.npz"), F=np.array(F, float), uid=uid)


def km(a, b):
    a, b = np.radians(a), np.radians(b); h = np.sin((a[0] - b[0]) / 2) ** 2 + np.cos(a[0]) * np.cos(b[0]) * np.sin((a[1] - b[1]) / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(h))


def model():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5))   # as in Tests 4 and 6


def listen_model():
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    # exactly Listen's own (engine.Survey.suggest): Perch plus the measured calls, three times
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), LogisticRegression(max_iter=4000, C=0.05, class_weight="balanced"))


def score():
    warnings.filterwarnings("ignore")
    from sklearn.model_selection import GroupKFold, StratifiedKFold
    z = np.load(OUT); X, uid = z["E"], z["uid"]
    m = np.load(OUT.with_name("SEA_full_measured.npz")); assert (m["uid"] == uid).all(); XL = np.hstack([X, np.repeat(m["F"], 3, axis=1)])
    man = {m["uid"]: m for m in json.loads((D / "manifest.json").read_text(encoding="utf8"))}
    raw = {r["chirovox"]: r for f in glob.glob(str(ROOT / "raw/*.json")) for r in json.load(open(f, encoding="utf8"))}
    y = np.array([man[u]["taxon"] for u in uid]); name = np.array([man[u]["locality"] for u in uid])
    pos = [(float(raw[u]["latitude"]), float(raw[u]["longitude"])) if u in raw and raw[u].get("latitude") and raw[u].get("longitude") else None for u in uid]
    out, rng = {"recordings": len(uid), "species": len(set(y)), "named places": len(set(name)), "without coordinates": sum(p is None for p in pos)}, np.random.default_rng(18)
    # places: names whose recordings lie within 5 km of each other are one place
    place = {n: n for n in set(name)}
    def root(n):
        while place[n] != n: n = place[n]
        return n
    pts = [(n, p) for n, p in {(n, p) for n, p in zip(name, pos) if p}]
    for i, (n, p) in enumerate(pts):
        for m, q in pts[:i]:
            if km(p, q) <= 5: place[root(n)] = root(m)
    merged = np.array([root(n) for n in name]); out["places after joining names within 5 km"] = len(set(merged))
    # ---- new places
    def folds(groups, seed):
        if groups is None: return StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)
        g = {v: i for i, v in enumerate(np.random.default_rng(seed).permutation(sorted(set(groups))))}
        k = np.array([g[v] % 5 for v in groups]); return [(np.flatnonzero(k != f), np.flatnonzero(k == f)) for f in range(5)]
    for label, groups, X, model_ in [(l + t, g, x, mo) for t, x, mo in (("", X, model), (", Listen", XL, listen_model))
                                     for l, g in (("sites mixed", None), ("new names (as in Test 6)", name), ("new places, 5 km or more apart", merged))]:
        S = np.zeros((len(y), 2)); N = np.zeros(len(y)); dist = defaultdict(list)
        for seed in range(5):
            for tr, te in folds(groups, seed):
                clf = model_().fit(X[tr], y[tr]); g = clf.predict(X[te])
                for i, p in zip(te, g):
                    if y[i] not in set(y[tr]): continue   # nothing to learn it from
                    ok = p == y[i]; S[i] += (ok, p.split()[0] == y[i].split()[0]); N[i] += 1
                    if groups is name and pos[i]:
                        d = [km(pos[i], pos[j]) for j in tr if y[j] == y[i] and pos[j]]
                        if d: dist["under 1 km" if min(d) < 1 else "1 to 5 km" if min(d) < 5 else "5 to 100 km" if min(d) < 100 else "over 100 km"].append((i, ok))
        r = S[N > 0] / N[N > 0, None]; b = [r[rng.integers(0, len(r), len(r))].mean(0) for _ in range(2000)]; lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
        out[label] = {"recordings": len(r), "species": round(r[:, 0].mean(), 3), "species_ci": [round(lo[0], 3), round(hi[0], 3)], "genus": round(r[:, 1].mean(), 3), "genus_ci": [round(lo[1], 3), round(hi[1], 3)]}
        if dist: out[label + ", by distance to the nearest training recording of the same species"] = {k: {"right": round(float(np.mean([o for _, o in v])), 3), "recordings": len({i for i, _ in v})} for k, v in dist.items()}
    X = z["E"]
    # ---- does variety help, with n different recordings either way?
    for n in (2, 3):
        by = defaultdict(lambda: defaultdict(list))
        for i, (s, p) in enumerate(zip(y, merged)): by[s][p].append(i)
        ok = [s for s, P in by.items() if any(len(v) >= n and len(P) - 1 >= n + 0 for v in P.values()) and len(P) >= n + 1]
        diff, a1, an = [], [], []
        for _ in range(200):
            one, many, test = [], [], []
            for s in ok:
                P = by[s]; full = [p for p, v in P.items() if len(v) >= n]; home = full[rng.integers(len(full))]; rest = [p for p in P if p != home]; rng.shuffle(rest)
                t = rest[0]; others = [home] + rest[1:]
                if len(others) < n: continue
                test += P[t]; one += rng.choice(P[home], n, replace=False).tolist(); many += [int(rng.choice(P[p])) for p in rng.permutation(others)[:n]]
            r = [np.mean([np.mean([a == s for a, s in zip(g, y[test]) if s == c]) for c in set(y[test])]) for g in (model().fit(X[k], y[k]).predict(X[test]) for k in (one, many))]
            a1.append(r[0]); an.append(r[1]); diff.append(r[1] - r[0])
        lo, hi = np.percentile(diff, [2.5, 97.5]); out[f"{n} recordings: one place against {n} places"] = {"species": len(set(y[one])), "one place": round(float(np.mean(a1)), 3), f"{n} places": round(float(np.mean(an)), 3),
            "gain": round(float(np.mean(diff)), 3), "range over draws": [round(float(lo), 3), round(float(hi), 3)], "better in": round(float(np.mean(np.array(diff) > 0)), 2)}
    (ROOT / "results").mkdir(exist_ok=True); (ROOT / "results/retest_sites.json").write_text(json.dumps(out, indent=1), encoding="utf8"); print(json.dumps(out, indent=1))


def one_at_a_time():
    """Part B changed two things at once: equal numbers of recordings, and neighbouring places counted as one. Here each of them alone."""
    warnings.filterwarnings("ignore")
    z = np.load(OUT); X, uid = z["E"], z["uid"]; man = {m["uid"]: m for m in json.loads((D / "manifest.json").read_text(encoding="utf8"))}; y = np.array([man[u]["taxon"] for u in uid]); name = np.array([man[u]["locality"] for u in uid])
    sys.path.insert(0, str(ROOT / "tools")); from better_names import data as places
    merged, out = places()[3], {}
    for tag, place in (("October's place names", name), ("places joined within 5 km", merged)):
        rng, n = np.random.default_rng(18), 2; by = defaultdict(lambda: defaultdict(list)); right = defaultdict(lambda: ([], []))
        for i, (s, p) in enumerate(zip(y, place)): by[s][p].append(i)
        ok = [s for s, P in by.items() if any(len(v) >= n for v in P.values()) and len(P) >= n + 1]
        for _ in range(200):
            one, many, test = [], [], []
            for s in ok:
                P = by[s]; full = [p for p, v in P.items() if len(v) >= n]; home = full[rng.integers(len(full))]; rest = [p for p in P if p != home]; rng.shuffle(rest); others = [home] + rest[1:]
                test += P[rest[0]]; one += rng.choice(P[home], n, replace=False).tolist(); many += [int(rng.choice(P[p])) for p in rng.permutation(others)[:n]]
            for k, tr in enumerate((one, many)):
                g = model().fit(X[tr], y[tr]).predict(X[test])
                for s in ok: right[s][k].append(np.mean(g[y[test] == s] == s))
        d = np.array([np.mean(b) - np.mean(a) for a, b in right.values()]); lo, hi = np.percentile([d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)], [2.5, 97.5])
        out[tag] = {"species": len(ok), "recordings per species on both sides": n, "one place": round(float(np.mean([np.mean(a) for a, _ in right.values()])), 3), "two places": round(float(np.mean([np.mean(b) for _, b in right.values()])), 3), "gain": round(float(d.mean()), 3), "95% over species": [round(float(lo), 3), round(float(hi), 3)]}
    (ROOT / "results/retest_sites_one_at_a_time.json").write_text(json.dumps(out, indent=1), encoding="utf8"); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"embed": embed_all, "measure": measure_all, "score": score, "one_at_a_time": one_at_a_time}[sys.argv[1]]()
