"""Test 25: does a bigger library help at new places? (rules: PROTOCOL_BETTER.md)

python tools/more_vietnam.py speed      how fast was each added file really recorded? -> data/windows/more_speed.json
python tools/more_vietnam.py embed      the same numbers per recording as for the old library -> data/windows/more_vietnam.npz
python tools/more_vietnam.py table      old and added recordings in one table of numbers, without any sound -> data/windows/more_table.npz
python tools/more_vietnam.py score [processes]      -> results/more_vietnam.json (needs only the table)
"""
import json, os, sys, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent; NEW, W = ROOT / "data/dataset/VN_more", ROOT / "data/windows"
sys.path[:0] = [str(ROOT / "tools"), str(ROOT.parent / "wildward-listen")]
CAP, DRAWS = 15, 20


def group(m): return f"{m['recorded_by'].strip()} | {m['device_model'].strip().upper()} | {m['rate']}"


def speed():
    """real rate = rate in the file, times the note inside it, or times 10 for the time-expansion detectors D240x and D980. Then the tone of constant-tone bats must fit."""
    import soundfile as sf
    from listen import calls, metadata
    from prepare_windows import load
    man = [m for m in json.loads((NEW / "manifest.json").read_text(encoding="utf8")) if "file" in m]; old = np.load(W / "SEA_full_measured_final.npz"); lib = {m["uid"]: m["taxon"] for m in json.loads((ROOT / "data/dataset/SEA_full/manifest.json").read_text(encoding="utf8"))}
    tone = defaultdict(list)
    for u, f in zip(old["uid"], old["F"].astype(float)):
        if np.isfinite(f[0]) and f[-1] == 1: tone[lib[str(u)]].append(f[0])
    fit = defaultdict(list); out = {}
    for n, m in enumerate(man):
        p = NEW / m["file"]
        try: m["rate"] = sf.info(str(p)).samplerate
        except sf.LibsndfileError: print("cannot be opened:", m["file"]); continue          # 10 files with a header of their own
        note = metadata.read(p).get("time_expansion")
        k = 1 if m["rate"] >= 192000 else note or (10 if m["device_model"].strip().upper() in ("D240X", "D980") else 0); out[m["uid"]] = {"group": group(m), "rate": m["rate"], "times": k}
        if k and len(tone[m["taxon"]]) >= 3 and len(fit[group(m)]) < 40:
            s = calls.summarise(calls.measure_calls(load(p, str(m["rate"] * k // 1000)))) or {}
            if str(s.get("shape", "")).startswith("CF"): fit[group(m)].append((m["taxon"], round(s["f_char_khz"] / float(np.median(tone[m["taxon"]])), 2)))
    res = {}
    for g in sorted({v["group"] for v in out.values()}): r = [x for _, x in fit[g]]; res[g] = {"files": sum(v["group"] == g for v in out.values()), "bats with a constant tone": len(r), "within 10%": round(float(np.mean([abs(x - 1) <= .1 for x in r])), 2) if r else None, "middle": round(float(np.median(r)), 3) if r else None}; print(g, res[g], fit[g][:6])
    (W / "more_speed.json").write_text(json.dumps({"groups": res, "files": out}, indent=0), encoding="utf8")


def embed_all():
    import time
    import tensorflow as tf; tf.config.threading.set_intra_op_parallelism_threads(3); tf.config.threading.set_inter_op_parallelism_threads(1)      # quiet: somebody sleeps next to this computer
    from listen import calls, embed
    from prepare_windows import call_windows, load
    S = json.loads((W / "more_speed.json").read_text(encoding="utf8")); good = {g for g, r in S["groups"].items() if r["middle"] and abs(r["middle"] - 1) <= .1 and r["within 10%"] >= .8}; print("groups with a sure speed:", good)
    man = [m for m in json.loads((NEW / "manifest.json").read_text(encoding="utf8")) if "file" in m and m["uid"] in S["files"] and S["files"][m["uid"]]["group"] in good and S["files"][m["uid"]]["times"]]; E, F, ids, t = [], [], [], time.time()
    for n, m in enumerate(man, 1):
        v = S["files"][m["uid"]]; x = load(NEW / m["file"], str(v["rate"] * v["times"] // 1000)); w = call_windows(x, 5)
        if w: E.append(embed.embed(w).mean(0)); F.append(calls.feature_vector(calls.summarise(calls.measure_calls(x)) or {})); ids.append(m["uid"])
        if n % 25 == 0: print(f"{n}/{len(man)} {time.time() - t:.0f} s", flush=True)
    np.savez_compressed(W / "more_vietnam.npz", E=np.array(E), F=np.array(F, float), uid=np.array(ids)); print("saved", len(ids))


def table():
    from better_names import D
    from name_a_few import load
    from final_listen import B
    E, _, y, place, day = load(); F = np.load(W / "SEA_full_measured_final.npz"); uid = F["uid"]; raw = {r["chirovox"]: r for f in (ROOT / "raw").glob("*.json") for r in json.loads(f.read_text(encoding="utf8"))}
    z = np.load(W / "more_vietnam.npz"); m = {q["uid"]: q for q in json.loads((NEW / "manifest.json").read_text(encoding="utf8"))}; pos = lambda u: (float(raw[u]["latitude"]), float(raw[u]["longitude"]))
    keep = [i for i, u in enumerate(z["uid"]) if str(raw[str(u)]["latitude"]).strip() and str(raw[str(u)]["longitude"]).strip()]
    np.savez_compressed(W / "more_table.npz", E=np.vstack([E, z["E"][keep]]).astype(np.float32), F=np.vstack([F["F"].astype(float), z["F"][keep]]), y=np.array(list(y) + [m[str(z["uid"][i])]["taxon"] for i in keep]), old=np.r_[np.ones(len(y), bool), np.zeros(len(keep), bool)],
                        place=np.array(list(place) + ["Vietnam/" + m[str(z["uid"][i])]["locality"].strip() for i in keep]), pos=np.array([pos(str(u)) for u in uid] + [pos(str(z["uid"][i])) for i in keep]), day=np.array(list(day) + [m[str(z["uid"][i])]["date"] for i in keep]), who=np.array([""] * len(y) + [m[str(z["uid"][i])]["recorded_by"] for i in keep])); print(len(y), "old", len(keep), "added")


def km(a, b):
    a, b = np.radians(a), np.radians(b); h = np.sin((a[..., 0] - b[..., 0]) / 2) ** 2 + np.cos(a[..., 0]) * np.cos(b[..., 0]) * np.sin((a[..., 1] - b[..., 1]) / 2) ** 2; return 12742 * np.arcsin(np.sqrt(h))


def data():
    z = np.load(W / "more_table.npz"); d = {k: z[k] for k in z.files}; rng = np.random.default_rng(25); y, pos, old = d["y"], d["pos"], d["old"]; n = len(y)
    near = km(pos[:, None], pos[None]) <= 5; new = np.full(n, -1); c = 0                          # places over old and added recordings, as in Test 18: chains of
    name = d["place"]; join = near | (name[:, None] == name[None]) & (np.char.str_len(name) > len("Vietnam/"))[:, None] | (old & (name == "Vietnam/"))[:, None] & (old & (name == "Vietnam/"))[None]      # 5 km or of one name; the old recordings without a name are one place there
    for i in range(n):
        if new[i] < 0:
            todo = [i]; new[i] = c
            while todo:
                j = todo.pop(); nb = np.flatnonzero(join[j] & (new < 0)); new[nb] = c; todo += nb.tolist()
            c += 1
    use = old.copy()                                                                               # at most 15 added recordings per species and place
    for s, p in sorted({(a, b) for a, b in zip(y[~old], new[~old])}): ix = np.flatnonzero(~old & (y == s) & (new == p)); use[rng.permutation(ix)[:CAP]] = True
    return d | {"near": near, "all_places": new, "use": use}


def fit(d, tr, te):
    from final_listen import listen
    return [(three[0] == d["y"][i], three[0].split()[0] == d["y"][i].split()[0], d["y"][i] in three) for i, (three, _) in zip(te, listen(d["E"].astype(float), d["F"], d["y"], tr, te))]


def job(a):
    warnings.filterwarnings("ignore"); d = job.d if hasattr(job, "d") else setattr(job, "d", data()) or job.d; what, p, k = a; y, old, use = d["y"], d["old"], d["use"]
    if what == "all":
        te = np.flatnonzero(use & (d["all_places"] == p)); tr = np.flatnonzero(use & (d["all_places"] != p)); te = te[np.isin(y[te], y[tr])]
        return [(what, k, int(i), *r) for i, r in zip(te, fit(d, tr, te))] if len(te) else []
    te = np.flatnonzero(old & (d["place"] == p)); A = np.flatnonzero(old & (d["place"] != p)); te = te[np.isin(y[te], y[A])]
    if not len(te): return []
    B = np.r_[A, np.flatnonzero(use & ~old & ~d["near"][:, old & (d["place"] == p)].any(1))]
    if what == "same number": rng = np.random.default_rng([25, k]); B = np.concatenate([rng.permutation(B[y[B] == s])[:(y[A] == s).sum()] for s in sorted(set(y[A]))])
    return [(what, k, int(i), *r) for i, r in zip(te, fit(d, A if what == "A" else B, te))]


def score():
    from multiprocessing import Pool
    d = data(); old = d["old"]; ps = sorted(set(d["place"][old])); jobs = [(w, p, 0) for p in ps for w in ("A", "B")] + [("same number", p, k) for p in ps for k in range(DRAWS)] + [("all", int(p), 0) for p in sorted(set(d["all_places"][d["use"]]))]
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 2) as pool: rows = sum(pool.imap_unordered(job, jobs, chunksize=1), [])
    by = defaultdict(lambda: defaultdict(list)); rng = np.random.default_rng(25)
    for r in rows: by[r[0]][r[2]].append(r[3:])
    def ci(v, pl, c, n=2000):
        q = sorted(set(pl)); w = {a: np.flatnonzero(pl == a) for a in q}; P = [v[np.concatenate([w[q[j]] for j in rng.integers(0, len(q), len(q))]), c].mean() for _ in range(n)]; R = [v[rng.integers(0, len(v), len(v)), c].mean() for _ in range(n)]
        return {"value": round(float(v[:, c].mean()), 3), "over recordings": [round(float(np.percentile(R, z)), 3) for z in (2.5, 97.5)], "over places": [round(float(np.percentile(P, z)), 3) for z in (2.5, 97.5)]}
    N = ("species", "genus", "among three"); out = {"old recordings": int(old.sum()), "added recordings": int((~old).sum()), "added, at most 15 per species and place": int((d["use"] & ~old).sum()), "species in the added ones": len(set(d["y"][~old])), "species only in the added ones": len(set(d["y"][~old]) - set(d["y"][old])), "added by": dict(Counter(d["who"][~old]))}
    ids = sorted(by["A"]); pl = d["place"][ids]; V = {w: np.array([np.mean(by[w][i], 0) for i in ids]) for w in ("A", "B", "same number")}; out["question 1"] = {"recordings": len(ids), "species": len(set(d["y"][ids])), "places": len(set(pl))}
    for w in V: out["question 1"][w] = {k: ci(V[w], pl, c) for c, k in enumerate(N)}
    for w in ("B", "same number"): out["question 1"][w + " minus A"] = {k: ci(V[w] - V["A"], pl, c) for c, k in enumerate(N)}
    out["question 1"]["by place"] = {str(p): [int((pl == p).sum()), round(float(V["A"][pl == p, 0].mean()), 2), round(float(V["B"][pl == p, 0].mean()), 2)] for p in sorted(set(pl))}
    V_place, ids = pl, sorted(by["all"]); pl = d["all_places"][ids]; v = np.array([np.mean(by["all"][i], 0) for i in ids]); out["question 2"] = {"recordings": len(ids), "species": len(set(d["y"][ids])), "places": len(set(pl.tolist())), **{k: ci(v, pl, c) for c, k in enumerate(N)}, "old recordings only": round(float(v[old[ids], 0].mean()), 3), "added recordings only": round(float(v[~old[ids], 0].mean()), 3)}
    # looked at after the result was known, so an observation and no test: where did the added recordings, all from Vietnam, help?
    land = np.array([p.split("/")[0] for p in V_place]); out["seen afterwards, by country"] = {c: {"recordings": int((land == c).sum()), "places": len(set(V_place[land == c])), "A": round(float(V["A"][land == c, 0].mean()), 3), "B": round(float(V["B"][land == c, 0].mean()), 3), "B minus A": ci((V["B"] - V["A"])[land == c], V_place[land == c], 0)} for c in sorted(set(land))}
    vn = np.array([d["pos"][i][0] > 8.3 for i in ids]) & np.array([102 < d["pos"][i][1] < 109.6 for i in ids]); out["question 2, by country"] = {c: {"recordings": int(w.sum()), "places": len(set(pl[w].tolist())), "species": len(set(d["y"][ids][w])), **{"right " + k: ci(v[w], pl[w], q) for q, k in enumerate(N)}} for c, w in (("Vietnam", vn), ("Malaysia and Indonesia", ~vn))}
    (ROOT / "results/more_vietnam.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf8"); print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__": {"speed": speed, "embed": embed_all, "table": table, "score": score}[sys.argv[1]]()
