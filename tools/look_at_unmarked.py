"""Pictures of random passes of the Jambi evenings, to look at by eye (Tests 17 and 20).

python tools/look_at_unmarked.py unmarked     100 random passes that carry no expert mark at all
python tools/look_at_unmarked.py aside        100 random passes without a mark that the filter of Test 20 would have set aside

Writes data/jambi/look/<which>_1.png to _5.png, 20 numbered pictures each, up to 1.2 seconds, 0 to half the recording rate.
What was seen on them stands in results/unmarked_look.json, by the same numbers.
"""
import json, sys, warnings
from pathlib import Path
import numpy as np, soundfile as sf
from PIL import Image, ImageDraw
from scipy import signal
HERE = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(HERE / "tools"), str(HERE.parent / "wildward-listen")]
import jambi_test as J
SEED = {"unmarked": 2030, "aside": 100}


def chosen(which):
    T, R = J.tags(), J.recs()
    free = lambda f, i: not any(min(R[f]["passes"][i][1], t["b"]) > max(R[f]["passes"][i][0], t["a"]) for t in T.get(f, []))
    every = [(f, i) for f, r in sorted(R.items()) for i in range(len(r["passes"]))] if which == "unmarked" else \
        [(f, i) for v in json.loads((J.J / "set_aside.json").read_text()).values() for f, i in v]
    every = [x for x in every if free(*x)]
    return [every[j] for j in np.random.default_rng(SEED[which]).permutation(len(every))[:100]], len(every), R


def picture(f, p, w=375, h=190):
    sr = sf.info(J.J / "audio" / f).samplerate; a = max(0, int((p[0] - .1) * sr))
    x = sf.read(J.J / "audio" / f, start=a, stop=a + int(min(1.2, p[1] - p[0] + .2) * sr), always_2d=True)[0][:, 0]
    S = 20 * np.log10(abs(signal.stft(x, sr, nperseg=512, noverlap=430)[2]) + 1e-9)
    S -= np.percentile(S, 50, axis=1, keepdims=True)                      # what is always there in a frequency goes to black
    return Image.fromarray((np.clip((S - 3) / 28, 0, 1)[::-1] * 255).astype("uint8")).resize((w, h)), sr


if __name__ == "__main__":
    warnings.filterwarnings("ignore"); which = sys.argv[1]; pick, n, R = chosen(which); out = J.J / "look"; out.mkdir(exist_ok=True)
    print(f"{n} passes, 100 drawn")
    for page in range(5):
        sheet = Image.new("RGB", (5 * 380, 4 * 206), "black"); d = ImageDraw.Draw(sheet)
        for k, (f, i) in enumerate(pick[page * 20:page * 20 + 20]):
            p = R[f]["passes"][i]; im, sr = picture(f, p); x, y = k % 5 * 380, k // 5 * 206
            sheet.paste(im, (x, y + 14)); d.text((x + 3, y + 2), f"{page * 20 + k + 1}: {f[:9]} {p[0]:.0f} s, {(p[4] or {}).get('f_char_khz')} kHz, 0 to {sr // 2000} kHz", fill="white")
        sheet.save(out / f"{which}_{page + 1}.png")
