"""Test 25: the ChiroVox recordings from Vietnam that our October list had left out (it kept only 384 and 500 kHz). Rules: PROTOCOL_BETTER.md

python tools/fetch_more_vietnam.py      -> raw/Vietnam_2026-12-30.json, data/dataset/VN_more/*.wav with manifest.json (not public). Can be stopped and started again.

For local, non-commercial tests only; the ChiroVox team knows of our work. One request at a time, with a pause. Before you run it, please ask them, and put your own name into UA in fetch_chirovox.py.
"""
import json, re, time
from pathlib import Path
from fetch_chirovox import BASE, get, get_json
ROOT = Path(__file__).resolve().parent.parent; OUT, LIST = ROOT / "data/dataset/VN_more", ROOT / "raw/Vietnam_2026-12-30.json"; PAUSE = .7


def sure(r):
    return bool(r["genus"].strip()) and re.fullmatch(r"[a-z]{3,}", r["species"].strip()) is not None and not re.search(r"cf|/|\bsp\b|aff|\?", r["taxonname"])


if __name__ == "__main__":
    if not LIST.exists(): LIST.write_text(json.dumps(get_json("getselectedlist=Country&value=Vietnam"), ensure_ascii=False), encoding="utf8")
    now = json.loads(LIST.read_text(encoding="utf8")); old = {r["chirovox"] for r in json.loads((ROOT / "raw/Vietnam.json").read_text(encoding="utf8"))}
    new = [r for r in now if r["chirovox"] not in old]; want = [r for r in new if sure(r)]; OUT.mkdir(parents=True, exist_ok=True)
    M = OUT / "manifest.json"; have = json.loads(M.read_text(encoding="utf8")) if M.exists() else []; done = {m["uid"] for m in have}; print(f"{len(now)} listed, {len(new)} not used before, {len(want)} with a sure name, {len(done)} already looked at", flush=True); mb = 0
    for n, r in enumerate(want, 1):
        u = r["chirovox"]
        if u in done: continue
        try:
            rand = get_json(f"getrandtext=UID&value={u}")[0]["randtext"]; time.sleep(PAUSE); meta = get_json(f"getrecord=UID_randtext&value={u}_{rand}"); meta = meta[0] if isinstance(meta, list) else meta; time.sleep(PAUSE); acc = str(meta.get("access", ""))
            row = {"uid": u, "taxon": f"{r['genus'].strip()} {r['species'].strip()}".replace("pearsoni", "pearsonii").replace("pearsoniii", "pearsonii"), "access": acc, **{k: r[k] for k in ("samplerate", "recording_type", "device", "device_model", "recorded_by", "method", "date", "locality", "latitude", "longitude")}}
            if acc.upper().startswith("CC BY"):
                wav = get(f"{BASE}/getphoto?ref={u}_{rand}.WAV"); time.sleep(PAUSE)
                if wav[:4] == b"RIFF" and len(wav) > 1000: row["file"] = f"{u}_{row['taxon'].replace(' ', '_')}.wav"; (OUT / row["file"]).write_bytes(wav); mb += len(wav) / 1e6
            have.append(row); M.write_text(json.dumps(have, ensure_ascii=False, indent=0), encoding="utf8")
        except Exception as e: print(u, type(e).__name__, str(e)[:120], flush=True); time.sleep(20)
        if n % 50 == 0: print(n, "of", len(want), round(mb), "MB", sum("file" in m for m in have), "files", flush=True)
    print("done", len(have), "looked at,", sum("file" in m for m in have), "files,", round(mb), "MB", flush=True)
