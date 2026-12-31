# batlab

Open experiments in recognising **Southeast Asian bat species from their echolocation calls**, and since December 2026 a first look at other animals, by [WildWard](https://wildward.github.io).

Most free bat-call AI was trained on European and North American bats. This repo tries a simple way to get further in Asia: reuse Google's **Perch 2.0** (a bioacoustics model trained mostly on birds; [its makers took all bat recordings out of the training data](https://arxiv.org/abs/2508.04665)) by time-expanding ultrasonic calls into its hearing range, then train a small classifier on top. The idea is not ours. [BattyBirdNET](https://github.com/rdz-oss/BattyBirdNET-Analyzer) did something similar with BirdNET, and [EarthChirp](https://ecoevorxiv.org/repository/view/13579/) (2026 preprint) slows insect and bat calls down for Perch 2.0 too. What we add are tests on Southeast Asian species at places the model has not heard.

## Results so far

| Test | Data | Result |
|---|---|---|
| ~~BatDetect2 v1.3.1, off the shelf~~ | 12 Malaysian recordings, 6 genera | Withdrawn: six of the files were read at the wrong speed, and the model never claimed to know Asian species (Test 1) |
| Spectrum baseline + logistic regression | 237 recordings, 21 Malaysian species | 73% species / 81% genus |
| **Perch 2.0 embeddings + logistic regression** | same | **81% species / 92% genus** |
| Perch 2.0, tested on place names kept out of the training | same | 53% species / 84% genus |
| **Perch 2.0, many sites** | 319 recordings, 34 species, 66 place names in Vietnam, Malaysia, Indonesia | **78% species (95% CI 73-82) / 91% genus (87-94); 62% (56-67) / 86% (82-89) at place names kept out of the training** |
| **Perch 2.0, 49 species** | 595 recordings, 85 place names, species that ChiroVox lists from 3 or more sites | **83% species (80-86) / 90% genus (87-92); 63% (59-67) / 82% (79-85) at place names kept out of the training** |
| **Perch 2.0, 91 species** | 855 recordings, 91 of the 103 confirmed species that ChiroVox has real-time recordings of (384 or 500 kHz) from Vietnam, Malaysia and Indonesia | **78% species (75-81) / 90% genus (87-91)** |
| Talking (distress) vs sonar, unseen species, matched species, site, method and device | 27 recordings, 9 species, one device | Call shape 1.00, Perch 0.95, background between calls 0.58 (chance 0.5); small set, no reliable call types found, details in Test 12 |
| Recording method (Test 13): library missing one method vs a species-matched control | 1,072 recordings, 122 species, 142 place names | Hand release -18 points, flight tent or enclosure -12, hand held -5 on calls recorded that way |
| **Europe, first test (Test 14): Hungary and Bulgaria** | 374 ChiroVox recordings, 28 species; about 8 per species and country | Train Bulgaria, test Hungary: 38% species / 57% genus (horseshoe bats 70%, FM and QCF bats 33%). Hungarian map squares (0.1 degree) kept out of the training: 43% with Hungarian calls, **49% with Bulgarian calls added**. Far too little data for a real tool |
| Telling the classifier the recording method (Test 15): three simple ways, each with a shuffled-label control | 339 European and 983 Southeast Asian recordings, place names (Europe: map squares of 0.1 degree) kept out of the training | No gain from the sound (within 1 point, intervals include zero). A species-mix prior adds 0.8 points in the Southeast Asian set only |
| Per-species accuracy at place names kept out of the training, and "answer only when sure" (Test 16) | 590 recordings, 47 species, 5 repeats | 11 of 41 species right 80%+ of the time, 10 below 50%; pairs inside a genus swap. Answering only the surer half lifts Listen from 63% to 82% species and 86% to 98% genus (at really new places only from 45% to 62% species), but a few species stay confidently wrong |
| **Really new places (Test 18)**: 5 km or more from every training place | 488 recordings, 38 species, 15 places | **45% species (41-49) / 81% genus (77-84)** with Listen's own recipe. Counted over places instead of recordings the intervals are 39-54 and 74-86. The number to expect somewhere new |
| More places instead of more recordings (Test 18) | 2 or 3 recordings per species, 27 and 11 species | No gain seen, in a weak test. Tests 4 and 6 had said +16 and +18 points; that was a mistake and is withdrawn |
| **First real evenings (Test 17)** | 45 hours from three sites in one oil palm plantation in Jambi, Sumatra, at least 600 m apart (Darras et al. 2021, CC BY) | **97% of 3,357 expert bat marks found at the right frequency** (a mark put down at random would count as found in 61%); 57% of all passes carry no mark: of 100 looked at as pictures (by an AI, not by a bat expert), 82 were insects or noise and 14 look like bats nobody marked. Ten labels per kind sort a third site 70% right, and **the plain call frequency does that just as well** (73%). Bat or not a bat: 0.88 after 25 labels, the best simple rule 0.82 |
| Better recipes for new places (Test 19): 48 of them, chosen without seeing the test places | 488 recordings, 38 species, 15 places | No gain (44% against 45%) |
| A ready-made filter for "not a bat" (Test 20) | trained on two plantation sites, tested on the third and on 741 library passes | Sets 31 to 39% of the other sounds aside (40% was needed) and loses library bats. Not adopted |
| **A new place, and its user names a few recordings** (Tests 21 to 23, final program) | 435 recordings, 44 species, 11 places | Right at the first try: 31% before any answer (28% of these recordings are of bats the library does not hold), **69%** after one recording per species, **82%** after three. Right one among the three suggestions: 57%, 88%, **94%**. After three, on recordings from another day: 75% and 91%. Bats not named there yet: 18% and 50% |
| Frequency and sound together (Test 24) | the evenings and the new places | +4 points on the evenings, -3 to -4 at new places. Not adopted |
| A bigger library for new places (Test 25): 416 more recordings, all from Vietnam | 488 recordings, 38 species, 15 places | No gain by our rule: +3 points, but the interval over places (-3 to +12) includes zero. Seen afterwards: +10 points in Vietnam, most of them at one expedition, -4 in Malaysia. With this library, every place the new one once: **54%** species, 87% genus (899 recordings, 44 places). These are other test recordings than for the 45% of Test 18, so it is not a step up. Split afterwards: 61% species in Vietnam (670, 35 places), 32% in Malaysia and Indonesia (229, 9 places) |
| **Another animal from a handful of examples (Test 26)**: gibbon, two hornbills, tarsier | 8 hours of marked recordings: 2 from Sabah, and one hour on two mornings in Sulawesi by three recorders at once. 66 marks, 54 different calls | With ten example clips each, Perch and a small classifier find all four: average precision 0.79 to 0.89 (1 is perfect, a guess gets 0.04 to 0.07). At the best cut-off, read from the test itself (90% of what is shown is right), at least one piece of 5 seconds is shown from 20 of 23 gibbon calls, 5 of 5 and 5 of 7 hornbill calls and on average 26 of 31 tarsier marks. Does not pass as we read our rule: for three of the four, one of the two big models already has a ready-made class that is as good or better |
| The same examples in the next forest (Tests 27 and 28) | 2,756 clips from other recorders in Danum, 209 clips from Maliau, roughly 100 km away | Same forest: AUC 0.99 for the gibbon, 1.00 for both hornbills. (A plain spectrum gets 0.93 to 1.00 there too, but at the cut-off where nine of ten clips shown are right it finds 5 to 61% of the clips with the animal, Perch 91 to 96%.) Next forest: 0.89 for the gibbon, below the 0.90 we had asked for, and the cut-off from Danum shows 32% of the other clips there instead of 2%. Three of these lie in the gibbon folder of the data set too, and more may be gibbons nobody marked. Three answers of each kind from the new forest do not help |
| **Frogs that are in neither list (Test 29)** | AnuraSet from Brazil: 1,612 marked minutes, 29 frogs. The names of three are in neither list, but one of them (*Elachistocleis matogrosso*) is today counted as *E. bicolor*, which both models have | Ten examples are not enough for the three: 6%, 13% and 40% of the pieces with them are found at the best cut-off, read from the test itself (8 of 10 shown are right). Half was needed. Of all 29 frogs 17 pass, but those are frogs Perch knows anyway, and on average its ready-made classes do as well without examples |
| A user who answers yes or no (Test 30): one example, then the program asks | the same 29 frogs and nights | Two no. With 50 answers none of the three passes, with 100 one does, but only just. Over all frogs the program's questions bring no clear gain over random pieces (+2 points after 50 answers, -3 to +8, 10 was asked). Seen afterwards: for the ten rarest frogs they double what is found (35% instead of 17%). For the others they are worse (59% instead of 65%): many of the pieces that count as "no" without being asked about hold the frog there, and the program's questions bring few real "no" against them |

**Words in the last four rows.** The *big models* are Perch 2.0 and BirdNET 3.0. Each has a list of more than ten thousand names, mostly species, and gives every sound a score for each name. The score for one name is its *ready-made class* for that animal (nothing to do with the classes of zoology). *In neither list*: neither of the two has the name. *Plain spectrum*: only the loudness in 64 frequency bands, without a big model. *Cut-off*: only what scores higher is shown. *Average precision* says how far up the right pieces stand in the list (1 is perfect; it is not the share of right answers). *AUC* says how often a clip with the animal scores higher than one without (1 is perfect, 0.5 is a guess). The 0.88 for bat or not a bat in Test 17 is an AUC too.

In the tests with library recordings of bats, scores are per recording (window predictions averaged; for Listen from Test 16 on, the windows themselves are averaged), with cross-validation grouped by recording so no recording is used for both training and testing. On the evenings (Tests 17, 20 and 24) marks and passes are counted. For the other animals it is pieces of 5 seconds (Tests 26, 29 and 30) or clips (27 and 28), and no example comes from a test recording. Chance depends on the test. For the bat species it is 5% with 21 species, 3% with 34, 2% with 47 to 49 and 1% with 91. For the genus, always answering *Hipposideros* would get 38% in the Malaysian set and 29 to 31% in the sets of 47 and 49 species.

**Rules first.** For Test 17 and for every test from 19 on, the rules (what is measured, and what counts as a success or a failure) were written down and saved in this repository before the run: [PROTOCOL_JAMBI.md](PROTOCOL_JAMBI.md), [PROTOCOL_BETTER.md](PROTOCOL_BETTER.md) and [PROTOCOL_ANIMALS.md](PROTOCOL_ANIMALS.md). They are published together with the results, so the order rests on the dates of our own commits (the rules of Test 29 were online before its result). Before the rules of Test 17 there was a small trial; the file describes it. Test 18 and the tests before 17 have no such file.

> **Correction, 24 Oct 2026:** 157 of the 237 recordings are stored in ChiroVox time-expanded (slowed 16x, saved at 24 kHz). The first version read them as real-time audio, which filtered most of their calls away. `prepare_windows.py` now uses the library's recorded sample rate. Every score went up; earlier numbers were 74% / 88% / 36%.

**In short:** the method learns Southeast Asian bat species from about ten examples each. At places it knows it names about four in five recordings right. Somewhere new it names the genus right for about four in five and the species for fewer than half. So we do not offer a ready-made "name my bats" model: [WildWard Listen](https://github.com/WildWard/listen) learns from each user's own calls instead, and three named recordings per species bring a new place from 31% to 82%. Scope: 47 species at places it knows, 38 at new places, and 44 species at 11 places for the test with named recordings. The widest set from the region held 94 species (Test 10), out of the more than 388 bat species that live there ([Yoh et al. 2022](https://doi.org/10.1016/j.ecolind.2022.108696)). Nearly all are clean close-range library recordings of caught bats, at most 15 per species. The model cannot tell when it hears a species it was never shown.

**Other animals (Tests 26 to 30, a first look):** taught with ten example clips, the same method finds a gibbon, two hornbills and a tarsier in recordings from the same forest. In the next forest it ranks the gibbon clips less well, and the cut-off no longer fits. For three rare frogs that are in neither list ten examples were not enough, and 50 yes-or-no answers were not enough either. Where a big model has a ready-made class for the animal, that class is often as good, but not always.

Details and caveats are in [FINDINGS.md](FINDINGS.md).

## How it works

1. `tools/fetch_dataset.py` downloads a small balanced sample of recordings from the [ChiroVox](https://www.chirovox.org) public bat call library (about one per second, licence noted per file). Please ask ChiroVox before you run it, and put your own name and address into `UA` in `tools/fetch_chirovox.py`.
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
../.venv/Scripts/python fetch_dataset.py Malaysia 12 14
../.venv/Scripts/python prepare_windows.py Malaysia 5
../.venv/Scripts/python embed_perch.py Malaysia
../.venv/Scripts/python evaluate.py Malaysia
```

On Mac and Linux it is `.venv/bin/python` instead of `.venv/Scripts/python`.

Perch 2.0 (CPU build, about 400 MB) is not fetched by these scripts. Get it once from Kaggle, before `embed_perch.py`: `python -c "import kagglehub; kagglehub.model_download('google/bird-vocalization-classifier/tensorFlow2/perch_v2_cpu/1')"`.

**Tests 26 to 30 (other animals)** need only open data, no ChiroVox lists and no Listen. The first lines of `tools/other_animals.py`, `gibbon_names.py`, `next_forest.py`, `animal_checks.py` and `frogs.py` show the commands. Put the files of one test into one folder and do not unpack them:
- Test 26: `ZenodoData.zip` from [record 10790619](https://zenodo.org/records/10790619), `training_data.zip` and `test_data.zip` from [record 18483496](https://zenodo.org/records/18483496) (1.6 GB).
- Tests 27 and 28: `testclips.zip` and `testclipsmaliau.zip` from [record 14213067](https://zenodo.org/records/14213067) (0.6 GB). They also need the numbers of Test 26.
- Tests 29 and 30: `raw_data.zip`, `strong_labels.zip` and `species.csv` from [record 8342596](https://zenodo.org/records/8342596) (7.2 GB).
- BirdNET 3.0, for Test 26: `BirdNET+_V3.0_Global_12K_FP32_Protobuf.zip` from [record 24362980](https://zenodo.org/records/24362980), this one unpacked, with `BirdNET+_V3.0_Global_12K_Labels.csv` next to the unpacked folder.
- The folder of Perch after the command above: `~/.cache/kagglehub/models/google/bird-vocalization-classifier/tensorFlow2/perch_v2_cpu/1`.

## Data and licences

- **No audio is included in this repo.** ChiroVox recordings are mostly CC BY-NC-ND 4.0. They were used locally for non-commercial research and are not redistributed. If you use them, cite: Görföl T. et al. (2022) *ChiroVox: a public library of bat calls.* PeerJ 10:e12445, and respect each recording's licence. Commercial use needs the rights holders' permission.
- **Test 17:** recordings by Kevin Darras, marks by Ellena Yusti, Ilham and Kevin Darras, checked by Joe Chun-Chia Huang, ecoSound-web collection 34, CC BY, described in [Darras et al. 2021](https://doi.org/10.1002/ece3.8356). They are not in this repo either.
- **Tests 26 to 28:** recordings and marks by Dena Clink, Abdul Hamid Ahmad and Johny Tasirin, three sets, all CC BY 4.0 (links in FINDINGS.md). The makers of the first Danum set (Test 26) ask to cite this paper too: Clink, Kier, Ahmad and Klinck (2023) [*A workflow for the automated detection and classification of female gibbon calls from long-term acoustic recordings.*](https://www.frontiersin.org/articles/10.3389/fevo.2023.1071640/full) Frontiers in Ecology and Evolution 11:1071640. The tarsier set belongs to [this preprint by Clink and Tasirin (2026)](https://ecoevorxiv.org/repository/view/11705/). The second sound model is [BirdNET+ V3.0](https://doi.org/10.5281/zenodo.24362980) by Mario Lasseck, Maximilian Eibl, Holger Klinck and Stefan Kahl (Apache 2.0). They are not in this repo either.
- **Tests 29 and 30:** recordings and marks from AnuraSet, an open set (CC0 in the paper, CC BY 1.0 on its Zenodo page): Cañas, J.S., Toro-Gómez, M.P., Sugai, L.S.M. et al. (2023) [*A dataset for benchmarking Neotropical anuran calls identification in passive acoustic monitoring.*](https://doi.org/10.1038/s41597-023-02666-2) Scientific Data 10:771. They are not in this repo either.
- **Result files:** `results/` holds the numbers behind most tests as small JSON files. In the names, `Malaysia` stands for Test 2, `SEA` for Tests 3 to 5, `SEA_full` for Tests 6, 8, 9 and 16, `SEA_all` for Test 7, `SEA_sites` for Test 10, `SEA_wide` for Tests 10, 13 and 15, `SEA_context` and `silence_control` for Test 12, `Europe` for Tests 14 and 15, and `retest_sites` for Test 18. The `site_curve` files belong to the withdrawn claim of Tests 4 and 6. `recordings_test18.csv` lists the 590 recordings of Test 18 by ChiroVox number, with the species and the place group (1 to 15). All other files begin with the name of the script in `tools/` that wrote them, with one exception: `unmarked_look` holds what an AI saw on the pictures that `look_at_unmarked.py` draws. FINDINGS.md names the script at each test.
- **Not here:** pictures made from other people's recordings, the single answers behind Test 16 (one file over 1 MB, written by `tools/per_species.py`), and ChiroVox's own lists with dates and coordinates (`raw/`). The scripts of Tests 12 to 15, of most tests from 18 to 25 and of the finished program read those lists, so they do not run from this repo alone. Some scripts also need [Listen](https://github.com/WildWard/listen) next to this folder, under the name `wildward-listen`. For parts of Tests 9 and 10, for the table of Test 11 and for the check of the finished program with the app's own pass finder no result file was kept.
- Perch 2.0: Google DeepMind, see its model card on Kaggle for its licence.
- BatDetect2: Mac Aodha et al., [github.com/macaodha/batdetect2](https://github.com/macaodha/batdetect2).
- Code in this repo: MIT licence.

## Want to help?

If you hold identified bat recordings from Southeast Asia, or you're tired of identifying calls by hand, we'd like to hear from you: **wildward.org@gmail.com**. The goal is a free, offline tool that researchers can train on their own species. What it needs most are identified recordings of bats flying free in the region.
