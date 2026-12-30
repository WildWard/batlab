# batlab

Open experiments in recognising **Southeast Asian bat species from their echolocation calls**, by [WildWard](https://wildward.github.io).

Most free bat-call AI was trained on European and North American bats. This repo tests how those tools do on Asian bats, and tries a simple alternative: reuse Google's **Perch 2.0** (a bioacoustics model trained mostly on birds) by time-expanding ultrasonic calls into its hearing range, then train a small classifier on top.

## Results so far

| Test | Data | Result |
|---|---|---|
| ~~BatDetect2 v1.3.1, off the shelf~~ | 12 Malaysian recordings, 6 genera | Withdrawn: six of the files were read at the wrong speed, and the model never claimed to know Asian species (Test 1) |
| Spectrum baseline + logistic regression | 237 recordings, 21 Malaysian species | 73% species / 81% genus |
| **Perch 2.0 embeddings + logistic regression** | same | **81% species / 92% genus** |
| Perch 2.0, tested on place names kept out of the training | same | 53% species / 84% genus |
| **Perch 2.0, many sites** | 319 recordings, 34 species, 66 sites in Vietnam, Malaysia, Indonesia | **78% species (95% CI 73-82) / 91% genus (87-94); 62% (56-67) / 86% (82-89) at place names kept out of the training** |
| **Perch 2.0, 49 species** | 595 recordings, 85 sites, each species at 3+ sites | **83% species (80-86) / 90% genus (87-92); 63% (59-67) / 82% (79-85) at place names kept out of the training** |
| **Perch 2.0, 91 species** | 855 recordings, every confirmed ChiroVox species in Vietnam, Malaysia, Indonesia | **78% species (75-81) / 90% genus (87-91)** |
| Talking (distress) vs sonar, unseen species, matched species, site, method and device | 27 recordings, 9 species, one device | Call shape 1.00, Perch 0.95, background between calls 0.58 (chance 0.5); small set, no reliable call types found, details in Test 12 |
| Recording method (Test 13): library missing one method vs a species-matched control | 1,072 recordings, 122 species, 142 sites | Hand release -18 points, flight tent or enclosure -12, hand held -5 on calls recorded that way |
| **Europe, first test (Test 14): Hungary and Bulgaria** | 374 ChiroVox recordings, 28 species; about 8 per species and country | Train Bulgaria, test Hungary: 38% species / 57% genus (horseshoe bats 70%, FM and QCF bats 33%). Unseen Hungarian sites: 43% with Hungarian calls, **49% with Bulgarian calls added**. Far too little data for a real tool |
| Telling the classifier the recording method (Test 15): three simple ways, each with a shuffled-label control | 339 European and 983 Southeast Asian recordings, unseen sites | No gain from the sound (within 1 point, intervals include zero). A species-mix prior adds 0.8 points in the Southeast Asian set only |
| Per-species accuracy at unseen sites and "answer only when sure" (Test 16) | 585 recordings, 47 species, unseen sites, 5 repeats | 11 of 41 species right 80%+ of the time, 10 below 50%; pairs inside a genus swap. Answering only the surer half lifts Listen from 63% to 82% species and 86% to 98% genus, but a few species stay confidently wrong |
| **Really new places (Test 18)**: 5 km or more from every training place | 488 recordings, 47 species, 15 places | **45% species (41-49) / 81% genus (77-84)** with Listen's own recipe. The number to expect somewhere new |
| More places instead of more recordings (Test 18) | 2 or 3 recordings per species, 27 and 11 species | No gain seen. Tests 4 and 6 had said +16 and +18 points; that was a mistake and is withdrawn |
<!-- t17 -->

Scores are per recording (window predictions averaged), with cross-validation grouped by recording so no recording is used for both training and testing. Chance is 5% for species and 14% for genus.

> **Correction, 24 Oct 2026:** 157 of the 237 recordings are stored in ChiroVox time-expanded (slowed 16x, saved at 24 kHz). The first version read them as real-time audio, which filtered most of their calls away. `prepare_windows.py` now uses the library's recorded sample rate. Every score went up; earlier numbers were 74% / 88% / 36%.

**In short:** the method learns Southeast Asian species from about ten examples each. At places it knows it names about four in five recordings right. Somewhere new it names the genus right for about four in five and the species for fewer than half. So we do not offer a ready-made "name my bats" model: [WildWard Listen](https://github.com/WildWard/listen) learns from each user's own calls instead. Scope: 91 of 390+ Southeast Asian species, mostly clean close-range library recordings, about ten per species. The model cannot tell when it hears a species it was never shown. Details and caveats are in [FINDINGS.md](FINDINGS.md).

## How it works

1. `tools/fetch_dataset.py` downloads a small balanced sample of recordings from the [ChiroVox](https://www.chirovox.org) public bat call library (politely rate-limited, licence noted per file).
2. `tools/prepare_windows.py` resamples to 384 kHz, high-passes at 12 kHz, and cuts the loudest call windows. Each window is 160,000 samples, so playing it at 32 kHz slows it down 12x and moves 12-192 kHz calls to 1-16 kHz.
3. `tools/embed_perch.py` turns each window into a 1536-number Perch 2.0 embedding.
4. `tools/evaluate.py` compares a hand-made spectrum baseline with Perch embeddings, at species and genus level.

`tools/fetch_chirovox.py` grabs the tiny 12-recording sample used for the BatDetect2 test.

## Run it

Python 3.12, CPU only.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
cd tools
python fetch_dataset.py Malaysia 12 14
python prepare_windows.py Malaysia 5
python embed_perch.py Malaysia
python evaluate.py Malaysia
```

Perch 2.0 (CPU build) is downloaded from Kaggle with `kagglehub` on first use.

## Data and licences

- **No audio is included in this repo.** ChiroVox recordings are mostly CC BY-NC-ND 4.0. They were used locally for non-commercial research and are not redistributed. If you use them, cite: Görföl T. et al. (2022) *ChiroVox: a public library of bat calls.* PeerJ 10:e12445, and respect each recording's licence. Commercial use needs the rights holders' permission.
- Perch 2.0: Google DeepMind, see its model card on Kaggle for its licence.
- BatDetect2: Mac Aodha et al., [github.com/macaodha/batdetect2](https://github.com/macaodha/batdetect2).
- Code in this repo: MIT licence.

## Want to help?

If you hold identified bat recordings from Southeast Asia, or you're tired of identifying calls by hand, we'd like to hear from you: **wildward.org@gmail.com**. The goal is a free, offline tool that researchers can train on their own species, and recordings from many sites are what it needs most.
