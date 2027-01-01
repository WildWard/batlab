"""Test 31, looked at after the result: are the marked bats that Listen takes for "not a bat" really bats? 120 pictures in a mixed order, to be judged without knowing which is which.
40 marked bats Listen loses after 1,000 answers from the same site, 40 marked bats it keeps, 40 passes without a mark it leaves out.

python tools/junk_pages_pictures.py FOLDER      six sheets and the key. What was seen on them stands in results/junk_pages_seen.json, by the same numbers.
"""
import json, sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from PIL import Image, ImageDraw
import junk_pages as P, jambi_test as J, look_at_unmarked as L

if __name__ == "__main__":
    warnings.filterwarnings("ignore"); out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(3232)
    z = np.load(J.J / "bat_or_not.npz"); rows = json.loads(str(z["rows"])); R = J.recs(); piles = {"lost": [], "kept": [], "left out": []}
    for pl in P.PL:
        E, F, y = P.site(pl); X = np.hstack([E, np.repeat(F, 3, axis=1)]); mine = [r for r in rows if J.place(r[0]) == pl]; o = rng.permutation(len(y)); test, pool = o[:1000], o[1000:]; q = P.chance(X, y, pool, test)
        for i, c in zip(test, q): piles["lost" if y[i] and c < .5 else "kept" if y[i] else "left out" if c < .5 else "-"].append(mine[i]) if (y[i] or c < .5) else None
    pick = [(k, v[j]) for k, v in piles.items() for j in rng.permutation(len(v))[:40]]; pick = [pick[j] for j in rng.permutation(len(pick))]
    (out / "key.json").write_text(json.dumps(pick)); print({k: len(v) for k, v in piles.items()})
    for page in range(6):
        sheet = Image.new("RGB", (4 * 470, 5 * 250), "black"); d = ImageDraw.Draw(sheet)
        for k, (_, (f, i, _y)) in enumerate(pick[page * 20:page * 20 + 20]):
            im, sr = L.picture(f, R[f]["passes"][i], 465, 232); x, yy = k % 4 * 470, k // 4 * 250; sheet.paste(im, (x, yy + 15)); d.text((x + 3, yy + 2), f"{page * 20 + k + 1}:  0 to {sr // 2000} kHz, {min(1.2, R[f]['passes'][i][1] - R[f]['passes'][i][0] + .2):.1f} s", fill="white")
        sheet.save(out / f"page_{page + 1}.png")
