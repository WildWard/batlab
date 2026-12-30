"""Test 20: is it a bat at all? (rules: PROTOCOL_BETTER.md)

python tools/is_it_a_bat.py embed      chosen passes of the Jambi evenings and of the library -> data/jambi/bat_or_not.npz, data/windows/library_passes.npz
python tools/is_it_a_bat.py library    only the library part of it again
python tools/is_it_a_bat.py score      results/is_it_a_bat.json ; the model for Listen -> results/bat_filter.npz (weights only, from CC BY recordings only)
"""
import json, sys, time, warnings
from collections import Counter
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(HERE / "tools"), str(HERE.parent / "wildward-listen")]
import jambi_test as J
OUT, LIB, SEA = J.J / "bat_or_not.npz", HERE / "data/windows/library_passes.npz", HERE / "data/dataset/SEA_full"
PL, KEEP = ("BP1", "BP2", "BP3"), .97


def kind(p, ts):
    """1 = at least half covered by bat tags and touched by no other tag; 0 = no tag, or only insect tags; None = something else"""
    over = [t for t in ts if min(p[1], t["b"]) > max(p[0], t["a"])]
    if not over: return 0
    if all(map(J.is_bat, over)): return 1 if J.covered(p, over) >= .5 * (p[1] - p[0]) else None
    return 0 if all("insect" in t["name"] for t in over) else None


def embed_all(only_library=False):
    from listen import calls, detect, embed
    T, R, rng = J.tags(), J.recs(), np.random.default_rng(20); pool = {(pl, k): [] for pl in PL for k in (0, 1)}
    for f, r in sorted(R.items()):
        if r["sr"] != 192000: continue
        for i, p in enumerate(r["passes"]):
            if (k := kind(p, T.get(f, []))) is not None: pool[J.place(f), k].append((f, i))
    rows = sorted((f, i, k) for (pl, k), v in pool.items() for f, i in (v[j] for j in rng.permutation(len(v))[:1000]))
    print({f"{a}:{b}": len(v) for (a, b), v in pool.items()}, "chosen", len(rows), flush=True)
    have = {}
    if (J.J / "chosen.npz").exists():      # Test 17 has embedded some of them already, in the same way
        z = np.load(J.J / "chosen.npz"); done = z["E"]; have = {(r["f"], r["i"]): done[n] for n, r in enumerate(json.loads(str(z["rows"])))}
    def run(items, windows_of, path, **extra):
        E, buf, own, t0 = np.zeros((len(items), 1536), np.float32), [], [], time.time()
        def flush():
            if buf:
                W, o = embed.embed(buf), np.array(own)
                for n in set(own): E[n] = W[o == n].mean(0)
                buf.clear(); own.clear()
        for n, it in enumerate(items):
            w = windows_of(it)
            if isinstance(w, np.ndarray): E[n] = w
            else: buf.extend(w); own.extend([n] * len(w))
            if len(buf) >= 48: flush(); print(f"{path.name} {n + 1}/{len(items)} {time.time() - t0:.0f} s", flush=True)
        flush(); np.savez_compressed(path, E=E, **extra)
    recs = {}
    def jambi(it):
        f, i, _ = it
        if (f, i) in have: return have[f, i]
        if f not in recs: recs.clear(); recs[f] = detect.Recording(J.J / "audio" / f)      # one evening at a time, they are big
        rec = recs[f]; p = R[f]["passes"][i]; o = max(0.0, p[0] - .6)
        return detect.pass_windows(rec.segment(o, p[1] + .6), detect.Pass(f, p[0], p[1], p[2], 0, p[3]), offset=o)
    if not only_library: run(rows, jambi, OUT, F=np.array([calls.feature_vector(R[f]["passes"][i][4]) for f, i, _ in rows], float), rows=json.dumps(rows))
    # the library: up to two passes with clean calls per recording
    lib, F, info = [], [], []
    for m in json.loads((SEA / "manifest.json").read_text(encoding="utf8")):
        path = SEA / m["file"]
        if not path.exists() or path.stat().st_size > 12e6: continue
        import soundfile as sf
        sr = sf.info(path).samplerate      # below 192 kHz a file is stored slowed down; above it the file is right even where the record says something else (14 recordings)
        rec = detect.Recording(path, round(float(m["samplerate_khz"]) * 1000 / sr) if sr < 192000 else 1); n = 0
        for p in sorted(detect.find_in(rec, m["file"]), key=lambda p: -p.snr_db if hasattr(p, "snr_db") else 0):
            o = max(0.0, p.start - .6); ar = rec.segment(o, p.end + .6, p.channel); clip = ar[int((p.start - o) * detect.SR): int((p.end - o) * detect.SR)]
            s = calls.summarise(calls.measure_calls(clip, rec.real_sr, ar))
            if calls.sound_type(s)["type"] == "unclear": continue
            lib.append(detect.pass_windows(ar, p, offset=o)); F.append(calls.feature_vector(s)); info.append([m["uid"], m["taxon"], m["samplerate_khz"], m["access"]]); n += 1
            if n == 2: break
    run(lib, lambda w: w, LIB, F=np.array(F, float), info=json.dumps(info))


def features(E, F): return np.hstack([E, np.repeat(F, 3, axis=1)])


def score():
    warnings.filterwarnings("ignore")
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    z = np.load(OUT); rows = json.loads(str(z["rows"])); X = features(z["E"], z["F"]); y = np.array([r[2] for r in rows]); f = np.array([r[0] for r in rows]); pl = np.array([J.place(x) for x in f])
    L = np.load(LIB); XL = features(L["E"], L["F"]); info = json.loads(str(L["info"])); out = {"passes": {p: [int(((pl == p) & (y == k)).sum()) for k in (1, 0)] for p in PL}}
    p_of = lambda m, A: m.predict_proba(A)[:, 1]
    def threshold(ix):
        """from scores of recordings the model has not seen, inside the training places"""
        s = np.zeros(len(ix))
        for a, b in GroupKFold(5).split(ix, y[ix], f[ix]): s[b] = p_of(J.model().fit(X[ix[a]], y[ix[a]]), X[ix[b]])
        return float(np.quantile(s[y[ix] == 1], 1 - KEEP))
    away = {}
    for p in PL:
        tr, te = np.flatnonzero(pl != p), np.flatnonzero(pl == p); th = threshold(tr); m = J.model().fit(X[tr], y[tr]); s = p_of(m, X[te]); bat = y[te] == 1; ins = np.isfinite(s) & ~bat
        out[p] = {"threshold": round(th, 4), "auc": round(float(roc_auc_score(y[te], s)), 3), "tagged bats that stay": round(float((s[bat] >= th).mean()), 3), "others set aside": round(float((s[~bat] < th).mean()), 3),
                  "library passes that stay": round(float((p_of(m, XL) >= th).mean()), 3)}
        away[p] = [rows[i][:2] for i, v in zip(te, s) if v < th and y[i] == 0]
    th = threshold(np.arange(len(y))); m = J.model().fit(X, y); s = p_of(m, XL); g = np.array([i[1].split()[0] for i in info])
    out["all three places"] = {"threshold": round(th, 4), "library passes that stay": round(float((s >= th).mean()), 3), "by genus": {k: [round(float((s[g == k] >= th).mean()), 2), int((g == k).sum())] for k in sorted(set(g))},
                               "by recording rate": {str(k): [round(float((s[[i[2] == k for i in info]] >= th).mean()), 2), sum(i[2] == k for i in info)] for k in sorted({i[2] for i in info})}}
    im, sc, lr = m.steps[0][1], m.steps[1][1], m.steps[2][1]
    np.savez_compressed(HERE / "results/bat_filter.npz", median=im.statistics_, mean=sc.mean_, scale=sc.scale_, weights=lr.coef_[0], bias=lr.intercept_[0], threshold=th)
    (J.J / "set_aside.json").write_text(json.dumps(away)); (HERE / "results/is_it_a_bat.json").write_text(json.dumps(out, indent=1), encoding="utf8"); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"embed": embed_all, "library": lambda: embed_all(True), "score": score}[sys.argv[1]]()
