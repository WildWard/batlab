"""Test 19, step 1: what Perch hears, three ways, for every window of the 590 library recordings (rules: PROTOCOL_BETTER.md).

python tools/better_inputs.py plain12 | clean12 | clean24     -> data/windows/inputs_<name>.npz
Saved per window: M = Perch's summary (1536), S = the strongest answer of each feature over its 16 x 4 time and pitch cells (1536), rec = number of the recording.
"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy import signal
ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data/dataset/SEA_full"
sys.path[:0] = [str(ROOT / "tools"), str(ROOT.parent / "wildward-listen")]
SR = 384_000


def clean(x: np.ndarray, strength: float = 3.0) -> np.ndarray:
    """Remove the steady noise of each pitch. The noise is what the quiet quarter of the recording holds at that pitch."""
    n, h = 1024, 256
    f, t, S = signal.stft(x, SR, nperseg=n, noverlap=n - h)
    P = np.abs(S) ** 2
    noise = np.percentile(P, 25, axis=1, keepdims=True) / 0.288      # the quiet quarter of exponential noise lies at 0.288 of its mean
    gain = np.sqrt(np.clip(1 - strength * noise / (P + 1e-20), 0, 1))
    gain = signal.convolve2d(gain, np.ones((3, 3)) / 9, mode="same")  # soft edges, so the cut itself makes no clicks
    return signal.istft(S * gain, SR, nperseg=n, noverlap=n - h)[1][:len(x)].astype(np.float32)


def main(kind: str) -> None:
    from listen import embed
    from prepare_windows import call_windows, load
    tf, model = embed._load()
    man = [m for m in json.loads((D / "manifest.json").read_text(encoding="utf8")) if (D / m["file"]).exists()]
    M, S, rec, t0, buf = [], [], [], time.time(), []
    def flush():
        if buf:
            o = model(inputs=tf.constant(np.stack([w for _, w in buf])))
            M.append(o["embedding"].numpy()); S.append(o["spatial_embedding"].numpy().max(axis=(1, 2))); rec.extend(n for n, _ in buf); buf.clear()
    for n, m in enumerate(man):
        x = load(D / m["file"], m.get("samplerate_khz", ""))
        if kind.startswith("clean"): x = clean(x)
        if kind.endswith("24"): x = signal.resample_poly(x, 2, 1).astype(np.float32)
        buf += [(n, w) for w in call_windows(x, 5)]
        if len(buf) >= 16: flush()
        if n % 50 == 49: print(f"{kind} {n + 1}/{len(man)} {time.time() - t0:.0f} s", flush=True)
    flush()
    np.savez_compressed(ROOT / f"data/windows/inputs_{kind}.npz", M=np.concatenate(M), S=np.concatenate(S), rec=np.array(rec), uid=np.array([m["uid"] for m in man]))
    print("saved", kind, len(rec), "windows", flush=True)


if __name__ == "__main__":
    for kind in sys.argv[1:]: main(kind)
