"""Pictures, sounds and numbers for the try-it page of the website (site/try.html).

python tools/make_try_page.py [folder]      writes <folder>/calls.js, calls.bin, and for every recording <number>.webp (one call), <number>_row.webp
                                            (a quarter of a second) and <number>.mp3 (the same, 20 times slower). Default: ../site/try

Only recordings by Neil M. Furey that ChiroVox marks CC BY 4.0. Every one is named with its ChiroVox number on the page. Five bats that differ well, one typical
recording of each as the example, the others drawn by chance. calls.bin holds what Listen learns from, for each recording: the 1,536 numbers of Perch 2.0
and the seven measurements. So the page can learn from the visitor in the same way as Listen (engine.Survey.suggest), without sending anything anywhere."""
import json, os, sys
from multiprocessing import Pool
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1")     # every process one core
import numpy as np, soundfile as sf
from PIL import Image
from scipy import signal
HERE = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(HERE / "tools"), str(HERE.parent / "wildward-listen")]
from listen import calls, detect
D = HERE / "data/dataset/SEA_full"
BATS = {"Rhinolophus affinis": ("Intermediate horseshoe bat", 4), "Hipposideros griffini": ("Griffin's leaf-nosed bat", 8), "Hipposideros gentilis": ("Andersen's leaf-nosed bat", 6),
        "Scotophilus kuhlii": ("Lesser Asian house bat", 8), "Myotis horsfieldii": ("Horsfield's bat", 9)}
TOP, LOW, ROW, ONE, EDGE, SLOWER, LOUD = 160.0, 25.0, .25, .06, .02, 20, .24        # kHz at the upper edge, and where the drawing begins; seconds of a row, of a single call, and more around it; how much slower; the highest peak of a sound, quiet on purpose: a page cannot turn the volume down on an iPhone
MINT, CREAM = np.array([111, 227, 165.]), np.array([253, 243, 227.])


def loudness(x, sr, hop):
    n = int(sr * .0014) // 2 * 2; return n, 20 * np.log10(np.abs(signal.stft(x, sr, nperseg=n, noverlap=n - hop, nfft=2048, boundary=None)[2]) + 1e-9)


def light(x, sr, quiet, width, height):
    """A piece of sound as light on nothing: height = pitch from 0 to TOP, brightness = loudness above quiet, the background of each pitch in the whole recording.
    x has EDGE seconds more on both sides."""
    e = int(EDGE * sr); hop = max(1, (len(x) - 2 * e) // (width * 3)); n, S = loudness(x, sr, hop); S = (S - quiet[:, None])[: int(round(TOP * 1000 / (sr / 2) * (S.shape[0] - 1))) + 1]
    S[: int(round(S.shape[0] * LOW / TOP))] = -99     # below is only what the filter left over
    v = np.clip((S - 14) / 26, 0, 1)[::-1] ** .75; a = (e - n // 2) // hop; v = v[:, a: a + (len(x) - 2 * e) // hop]
    v = np.maximum.reduceat(v, np.linspace(0, v.shape[1], width, endpoint=False).astype(int), axis=1)     # the loudest of each little piece, or a thin stroke fades away
    a = np.asarray(Image.fromarray((v * 255).astype("uint8")).resize((width, height), Image.LANCZOS), float) / 255
    return Image.fromarray(np.dstack([MINT + (CREAM - MINT) * a[..., None] ** 1.5, a[..., None] * 255]).clip(0, 255).astype("uint8"), "RGBA")


def clearest(a):
    """The clearest pass of a recording: the sound around it, its rate, and the calls of its main bat."""
    path, khz = a; sr = sf.info(path).samplerate; rec = detect.Recording(path, round(khz * 1000 / sr) if sr < 192000 else 1); best = None
    for p in detect.find_in(rec, path.name):
        o = max(0.0, p.start - .6); ar = rec.segment(o, p.end + .6, p.channel); clip = ar[int((p.start - o) * detect.SR): int((p.end - o) * detect.SR)]
        got = calls.measure_calls(clip, rec.real_sr, ar); main = calls.dominant(got) if got else []
        if len(main) >= 3:
            worth = np.median(sorted((c.snr_db for c in main), reverse=True)[:5])
            if best is None or worth > best[0]: best = (worth, clip, main)
    return best


def make(job):
    """One recording: its two pictures and its sound. Gives back what the page has to know about it."""
    out, number, bat, uid, clip, main, example = job; sr = detect.SR; clip = signal.sosfiltfilt(signal.butter(4, 15000, "highpass", fs=sr, output="sos"), clip.astype(float))
    quiet = np.percentile(loudness(clip, sr, 256)[1], 30, axis=1); at, ms = (np.median([getattr(c, k) for c in main]) for k in ("f_char_khz", "duration_ms")); fits = [c for c in main if abs(c.f_char_khz / at - 1) < .15 and .5 < c.duration_ms / ms < 2] or main     # a noise can lie among the calls, and two can run into one
    loud = sorted(fits, key=lambda c: c.snr_db)[int(.7 * len(fits))]; t = np.array([c.t_start for c in main]); w = np.array([c.snr_db for c in main]); starts = [max(0.0, c.t_start - .02) for c in main]; s = max(starts, key=lambda a: w[(t >= a) & (t + .01 <= a + ROW)].sum())
    def piece(a, seconds):
        a = int(a * sr); n = int(seconds * sr); pad = max(0, -a); x = clip[max(0, a): a + n]; return np.pad(x, (pad, n - pad - len(x)) if n - pad - len(x) > 0 else (pad, 0))[:n]
    middle = loud.t_start + loud.duration_ms / 2000; light(piece(middle - ONE / 2 - EDGE, ONE + 2 * EDGE), sr, quiet, 76, 480).save(out / f"{number}.webp", quality=82, method=6)
    light(piece(s - EDGE, ROW + 2 * EDGE), sr, quiet, 640, 480).save(out / f"{number}_row.webp", quality=82, method=6); x = piece(s, ROW)
    x = x * signal.windows.tukey(len(x), .06); y = signal.resample_poly(x, 24000, sr // SLOWER); sf.write(out / f"{number}.mp3", (y / np.abs(y).max() * LOUD).astype("float32"), 24000, format="MP3")
    return {"bat": bat, "id": uid, "khz": round(float(loud.f_char_khz), 1), "ms": round(float(loud.duration_ms), 1), **({"example": True} if example else {})}


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "site/try"; out.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(2027)
    man = {m["uid"]: m for m in json.loads((D / "manifest.json").read_text(encoding="utf8"))}; z, f = np.load(HERE / "data/windows/SEA_full_recordings.npz"), np.load(HERE / "data/windows/SEA_full_measured_final.npz")
    assert list(z["uid"]) == list(f["uid"]); at = {u: i for i, u in enumerate(z["uid"])}; chosen = []
    may = {b: sorted(u for u, m in man.items() if m["taxon"] == b and m["access"] == "CC BY 4.0" and "Furey" in str(m.get("recorded_by")) and u in at) for b in BATS}
    with Pool(6) as pool: clear = dict(zip(sum(may.values(), []), pool.map(clearest, [(D / man[u]["file"], float(man[u]["samplerate_khz"])) for v in may.values() for u in v])))
    for bat, (_, n) in BATS.items():
        ok = [(u, clear[u]) for u in may[bat] if clear[u]]
        example = sorted(ok, key=lambda t: t[1][0])[len(ok) // 2]; rest = [t for t in ok if t is not example]; pick = [rest[i] for i in rng.permutation(len(rest))[:n]]; print(bat, "usable", len(ok), "example", example[0], "others", len(pick)); assert len(pick) == n
        chosen += [(bat, *example, True)] + [(bat, *t, False) for t in pick]
    order = [i for i, c in enumerate(chosen) if c[3]] + [i for i in rng.permutation(len(chosen)) if not chosen[i][3]]
    with Pool(6) as pool: items = pool.map(make, [(out, number, bat, uid, clip, main, example) for number, (bat, uid, (_, clip, main), example) in enumerate(chosen[i] for i in order)], chunksize=1)
    E = np.stack([z["E"][at[c["id"]]] for c in items]); F = np.stack([f["F"][at[c["id"]]] for c in items]).astype(float); scale = float(np.abs(E).max()) / 32767
    (out / "calls.bin").write_bytes(np.round(E / scale).astype("<i2").tobytes())
    data = {"bats": [{"latin": b, "name": n} for b, (n, _) in BATS.items()], "calls": items, "measures": [[None if not np.isfinite(v) else round(float(v), 3) for v in r] for r in F], "scale": scale, "top": TOP, "row": ROW, "one": ONE, "slower": SLOWER}
    (out / "calls.js").write_text("// Written by batlab/tools/make_try_page.py. Recordings: Neil M. Furey, ChiroVox, CC BY 4.0\nconst TRY = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf8")
    print(len(items), "recordings,", round(sum(p.stat().st_size for p in out.iterdir()) / 1e6, 2), "MB in all;", {k: round(sum(p.stat().st_size for p in out.glob(k)) / 1e3) for k in ("*.webp", "*_row.webp", "*.mp3", "calls.*")}, "kB")
