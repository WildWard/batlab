"""Test 17, step 1: Listen's passes and call measurements for every Jambi recording (rules: PROTOCOL_JAMBI.md).
Writes data/jambi/passes.jsonl, one line per recording. Can be stopped and started again."""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE.parent / "wildward-listen"))
AUDIO, OUT = HERE / "data/jambi/audio", HERE / "data/jambi/passes.jsonl"


def one(name):
    from listen import calls, detect
    r = detect.Recording(AUDIO / name)
    out = []
    for p in detect.find_in(r, name):
        o = max(0.0, p.start - 0.6)
        around = r.segment(o, p.end + 0.6, p.channel)
        clip = around[int((p.start - o) * detect.SR): int((p.end - o) * detect.SR)]
        out.append([p.start, p.end, round(detect.peak_frequency_khz(clip, r.real_sr), 1), p.snr_db, calls.summarise(calls.measure_calls(clip, r.real_sr, around))])
    return {"file": name, "seconds": r.duration, "sr": r.real_sr, "passes": out}


if __name__ == "__main__":
    done = {json.loads(l)["file"] for l in OUT.open(encoding="utf8")} if OUT.exists() else set()
    todo = sorted((p for p in AUDIO.glob("*.flac") if p.name not in done), key=lambda p: -p.stat().st_size)
    t = time.time()
    with Pool(5) as pool, OUT.open("a", encoding="utf8") as f:
        for n, r in enumerate(pool.imap_unordered(one, [p.name for p in todo]), 1):
            f.write(json.dumps(r, default=float) + "\n"); f.flush()
            print(f"{n}/{len(todo)} {r['file']} {r['seconds'] / 60:.0f} min, {len(r['passes'])} passes, {time.time() - t:.0f} s", flush=True)
