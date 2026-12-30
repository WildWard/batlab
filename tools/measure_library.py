"""The calls of the 590 library recordings, measured by the WildWard Listen next to this repo. python tools/measure_library.py <name>  -> data/windows/SEA_full_measured_<name>.npz"""
import json, sys
from multiprocessing import Pool
import numpy as np
import better_names as B
sys.path.insert(0, str(B.ROOT.parent / "wildward-listen"))


def one(a):
    from listen import calls
    from prepare_windows import load
    n, f, khz = a; return n, calls.feature_vector(calls.summarise(calls.measure_calls(load(B.D / f, khz))) or {})


if __name__ == "__main__":
    man = {m["uid"]: m for m in json.loads((B.D / "manifest.json").read_text(encoding="utf8"))}; uid = np.load(B.W / "SEA_full_recordings.npz")["uid"]; F = np.full((len(uid), 7), np.nan)
    with Pool(4) as p:
        for i, v in p.imap_unordered(one, [(i, man[u]["file"], man[u].get("samplerate_khz", "")) for i, u in enumerate(uid)]): F[i] = v
    np.savez_compressed(B.W / f"SEA_full_measured_{sys.argv[1]}.npz", F=F, uid=uid); print("measured", len(F))
