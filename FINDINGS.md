# batlab findings

Every test we ran on recognising bats from their calls, and since Test 26 other animals too, in the order we ran them, with the ones that failed.

> **Corrections of 30 December 2026.** A review of our own work found four mistakes. What is withdrawn stays readable where it stands, struck through or marked.
> 1. **Test 1:** six of the twelve files were read 16 times too slow. What it says about calls BatDetect2 "did not find" is withdrawn.
> 2. **Tests 4 and 6:** the gain from more recording sites was not measured with the same amount of data. Repeated properly in Test 18.
> 3. **Tests 2, 3, 5, 6, 8, 9, 10, 11, 13, 15 (Southeast Asia) and 16:** "unseen sites" there means place names kept out of the training, and many of them lie close to a place that was used. How much that matters is in Test 18. (This one is not marked again in each test.)
> 4. **Tests 11 and 16:** the "real survey night" was a set of 48 library recordings with night-time file names. The first real evenings, 45 hours from three oil palm plantation sites in Sumatra, are in Test 17 ([rules](PROTOCOL_JAMBI.md)). The bats are found, learning from a few answers works, and the plain call frequency tells the sound types apart as well as the program does.
>
> Smaller corrections of the same day, made in the text: how the twelve files of Test 1 are stored; the licence note; the number of bat species in the region; which ChiroVox species Tests 3, 6 and 7 hold; the number of genera in Tests 7 and 10 (27 and 35, not 28 and 36), and what that mistake did to the genus scores (note under Test 6); one example in Test 8; the sample of Test 14; which set of Test 15 is mostly free flight; two numbers in Test 16. The older versions are in the history of this file.

## Test 1: BatDetect2 v1.3.1 (off the shelf) on Southeast Asian bats (2026-10-24) Partly withdrawn

> **Correction, 30 December 2026.** Six of these twelve recordings are stored slowed down 16x, and BatDetect2 was run without being told so. The zeros in the table for *Hipposideros dyacorum*, *Rhinolophus creaghi*, *Miniopterus australis* and *Murina suilla* are our mistake, not a weakness of BatDetect2, and the remark about its 120 kHz ceiling does not follow from them. (*Kerivoula hardwickii* was read at the right speed, so its zero stands.) "0 of 12 species" was certain in advance, because the model only knows British species and never claimed more. What remains: it needs retraining before it can name bats of this region, as its authors say. We will repeat the test with the right settings or drop it.

**Data:** 12 ChiroVox recordings from Malaysia, 6 genera, 2 each, recorded at 384-500 kHz, six of them stored slowed down 16x (`data/chirovox/manifest.json`). Several of these species also occur in the Philippines (Myotis horsfieldii, Myotis muricola, Miniopterus australis, Kerivoula hardwickii, Hipposideros bicolor).
**Run:** `batdetect2 detect data/chirovox results/batdetect2 0.3` on CPU, 3.4 min.

| Recording (true species) | Calls detected | BatDetect2's top guess |
|---|---|---|
| Hipposideros bicolor | 8 | Nyctalus leisleri (European) ❌ |
| Hipposideros dyacorum | 0 | none |
| Rhinolophus creaghi (x2) | 0 | none |
| Miniopterus australis (x2) | 0 | none |
| Kerivoula hardwickii | 0 | none |
| Kerivoula minuta | 16 | Nyctalus leisleri ❌ |
| Murina suilla | 0 | none |
| Murina rozendaali | 13 | Eptesicus serotinus ❌ |
| Myotis horsfieldii | 29 | Myotis bechsteinii (European) ❌ |
| Myotis muricola | 25 | Myotis alcathoe (European) ❌ |

**Result:**
- ~~It found calls in only **5 of 12** recordings, and **0 of 6** for the high-frequency horseshoe/leaf-nosed/bent-winged group (Rhinolophus, Hipposideros dyacorum, Miniopterus). This is consistent with its \~120 kHz ceiling.~~ Withdrawn, see the correction above.
- ~~Species names were **0 of 12 correct**.~~ Certain in advance, see the correction above: it only knows UK/European species, so every Asian bat gets a European label.
- The genus came out right only for the two Myotis.

~~**Meaning:** the off-the-shelf tool cannot be used for Southeast Asian bats. That's the gap, now shown on real data and not just from papers.~~ Withdrawn. What remains is in the correction above.

**Caveats:** this is a tiny sample at the default threshold of 0.3. Some hand-release recordings may be quiet. ~~It still gives a clear direction.~~ Withdrawn with the rest.

## Next tests
1. Perch 2.0 embeddings: do calls of the same species cluster together? (needs a time-expansion / resampling check, since Perch was built for audible sound)
2. BatSpot (2026, retrainable)
3. A simple custom classifier on ChiroVox Malaysia + Vietnam (non-commercial, local only, per the CC BY-NC-ND licence)

## Data licence
Most ChiroVox recordings are CC BY-NC-ND 4.0 (480 of the 590 in Test 18; the other 110 are CC BY 4.0, all recorded by Neil M. Furey). We use them locally and non-commercially and never redistribute them. Cite: Görföl et al. 2022, *ChiroVox: a public library of bat calls*, PeerJ 10:e12445. Commercial use needs the contributors' permission.

## Test 2: Perch 2.0 embeddings vs a simple baseline, 21 Malaysian species (2026-10-24)

**Data:** 237 ChiroVox recordings from Malaysia, 21 species (up to 12 recordings each), 1106 call windows (5 loudest 0.42 s windows per recording, 384 kHz). Perch input = the window time-expanded 12x (384 kHz played as 32 kHz), so 12-192 kHz calls land at 1-16 kHz.
**Classifier:** logistic regression on top of the features. Recording-level score = average over its windows. 5-fold, grouped by recording (no window from a test recording is ever seen in training).

| Features | Species (21, chance 5%) | Genus (chance 14%) |
|---|---|---|
| Baseline: mean spectrum of loudest frames | 67% | 79% |
| **Perch 2.0 embeddings (bird model, time-expanded)** | **74%** | **88%** |

- A bird model that never heard an ultrasonic bat call beats a hand-made spectrum baseline, using about 10 labelled recordings per species. Transfer learning works across taxa.
- Best: Chaerephon plicatus, Hipposideros kunzi, Miniopterus australis, Rhinolophus lepidus (100%). Worst: Kerivoula hardwickii (33%), Hipposideros cervinus (42%), Kerivoula pellucida (50%).

**Honest caveat, the important one:** when the test is harder, never testing on a **site** seen in training (16 localities, grouped by locality), species accuracy drops to **36%** (still about 7x chance, 209 recordings). Part of the 74% comes from recordings at the same site sounding alike (same equipment, same environment, sometimes the same individuals). This is the known "models don't transfer between sites" problem from the literature (Tuia et al. 2022).

**What it means:**
1. The approach works (74% from tiny data), but accuracy falls at a new site. *(Corrected 30 December 2026: this line went on to say that field-ready accuracy needs "recordings from many sites and devices". Test 18 could not confirm that.)*
2. Next technical steps: per-site normalisation, more windows per recording, data from Vietnam/Indonesia/Thailand in ChiroVox, and a small fine-tuned model if embeddings plateau.

## Correction: time-expanded files (2026-10-24, later the same day)

**Bug:** 157 of the 237 Malaysian recordings are stored by ChiroVox time-expanded (a 384 kHz recording slowed 16x and saved at 24 kHz; the metadata gives the real rate). Test 2 resampled them as if they were real-time 24 kHz audio, so after the 12 kHz high-pass most of their calls were gone. Checked on a Hipposideros cervinus file: stored peak 7.2 kHz x 16 = 114.9 kHz, its known call frequency.

**Fix:** `prepare_windows.load` uses the recorded sample rate from the manifest when the file rate is below 192 kHz.

**Corrected results** (same split as Test 2):

| Features | Species | Genus | Species, unseen sites | Genus, unseen sites |
|---|---|---|---|---|
| Baseline spectrum | 73% | 81% | 45% | 59% |
| **Perch 2.0, time-expanded 12x** | **81%** | **92%** | **53%** | **84%** |

Site normalisation (subtracting each site's mean embedding) made unseen-site accuracy worse (37% to 26-30% on the buggy run), because sites differ in species mix, so the site mean carries species information. *(Corrected 30 December 2026: this line went on to say "The fix for unseen sites is more sites per species, not normalisation". Test 18 could not confirm that.)*

## Test 3: many sites, three countries (2026-10-24, night)

**Data:** 319 ChiroVox recordings, 34 species that ChiroVox lists from 3 or more sites, **66 sites** in Vietnam (166), Malaysia (142) and Indonesia (11). Sampled round-robin across sites (`tools/fetch_multisite.py`, files over 8 MB skipped, 1.2 GB cap). Same pipeline as Test 2 (time-expanded files read correctly).

| Features | Species (34, chance 3%) | Genus | Species, unseen sites | Genus, unseen sites |
|---|---|---|---|---|
| Baseline spectrum | 63% | 68% | 47% | 53% |
| **Perch 2.0, time-expanded 12x** | **78%** | **91%** | **62%** | **86%** |

95% confidence intervals (Wilson): species 73-82%, genus 87-94%, unseen-site species 56-67%, unseen-site genus 82-89%.

The rise from 53% (Test 2) to 62% on unseen sites is suggestive but **not a fair comparison**: different species sets and datasets. ~~The controlled test below is the real evidence.~~ Withdrawn, see Test 18.

## Test 4: controlled, does site variety help? (`tools/site_curve.py`) Withdrawn, see Test 18

> **Correction, 30 December 2026.** The training sets did not hold the same amount of data. Where a species had fewer than four recordings at the chosen sites, the script trained on fewer, and drew them with repeats, so "1 site" mostly meant one or two different recordings and "4 sites" meant four. The gain below mixes variety with more data.

18 species with recordings from 5 or more sites. Each repeat holds out one site per species as the test, then trains on recordings from k other sites, ~~always using the **same number of training recordings (4 per species)**, so only site variety changes~~. 40 repeats.

| Training sites | Accuracy on the held-out site (mean, 95% range over repeats) |
|---|---|
| 1 | 49% (29-67%) |
| 2 | 58% (42-78%) |
| 3 | 62% (46-79%) |
| 4 | 65% (51-77%) |

~~Paired on the same test, 4 sites vs 1: **+16 points (95% bootstrap CI +13 to +20), better in 90% of repeats.**~~ Withdrawn, see above. Caveat: repeats share test sites, so the interval is somewhat optimistic; 18 species only.

## Limits of all tests so far
- **Coverage:** 91 of more than 388 Southeast Asian bat species ([Yoh et al. 2022](https://doi.org/10.1016/j.ecolind.2022.108696)) as of Test 7 (corrected). Species the model never heard get forced into the nearest known one; open-set detection is not done yet.
- **Recordings:** mostly hand-release or close-range library calls, cleaner than passive survey recordings.
- **Sample size:** about ten recordings per species; per-species accuracy is very uncertain (roughly plus or minus 25 points).
- **Next:** test on real passive survey nights with expert labels, from partners.


## Test 5: can the model say "I don't know this species"? (`tools/open_set.py`) Negative result

Leave-one-species-out on the 34-species multi-site set: train on every species but one, then score how unfamiliar each test recording looks. Known test recordings come from held-out sites.

| Unfamiliarity score | AUROC (1.0 perfect, 0.5 chance) |
|---|---|
| 1 minus top classifier probability | 0.46 |
| Distance to nearest species centroid (Perch embedding) | 0.54 |
| Mean distance to 3 nearest training recordings | 0.52 |
| Distance from each known species' measured call-frequency range | 0.51 |

**None works.** A species the model never heard looks no more unusual than a known species recorded at a new site: site and device differences are as large as many species differences in this data. With 33 known species, their call-frequency ranges also cover almost the whole band, so frequency alone can't flag newcomers either.

**What Listen does instead:** it says plainly that it only suggests species it knows, and it has a "Not in my library" button. Passes labelled that way become an "Unknown" class, so similar-sounding passes get routed there instead of forced into a wrong species (in a test, labelling one 42-pass group sent 22 more passes to Unknown). Proper open-set detection remains an open problem; more species and real survey data should help.

## Test 6: 49 species, 85 sites, six countries searched (2026-10-25)

**Data:** 595 ChiroVox recordings of 49 species that ChiroVox lists from 3 or more sites, **85 sites**. For five of them the files we could get come from only one or two (*Hipposideros kunzi, Miniopterus magnater, Rhinolophus microglobosus, R. lepidus, R. stheno*). Countries searched: Malaysia, Vietnam, Indonesia, Cambodia, Thailand, Laos; only the first three had usable recordings. Same fetcher and pipeline as Test 3, no data cap (`fetch_multisite.py SEA_full 15 3 ...`). Some species have fewer than 15 recordings because ChiroVox holds fewer, some files are restricted or over 8 MB.

| Features | Species (49, chance 2%) | Genus | Species, unseen sites | Genus, unseen sites |
|---|---|---|---|---|
| Baseline spectrum | 69% | 70% | 51% | 53% |
| **Perch 2.0, time-expanded 12x** | **83% (80-86)** | **90% (87-92)** | **63% (59-67)** | **82% (79-85)** |

Brackets: 95% Wilson intervals. With 15 more species, a harder task, accuracy held (unseen-site species 62% to 63%) or rose (species 78% to 83%). Genus on unseen sites dipped 86% to 82%, inside overlapping intervals.

*(Added 30 December 2026: 25 of these recordings carry the genus "Rhinolophus " with a stray space at the end, as ChiroVox has it, and were counted as a genus of their own. So the genus scores of Tests 6, 7, 9 and 10 are too low, by about 4 points at unseen sites (Test 9 has 82%, Test 16 has 86% on the same recordings) and by less where places are mixed. The dip above probably comes from this too. Tests 11, 16 and 18 take the genus from the species name.)*

**Site variety (withdrawn, same mistake as Test 4, see Test 18) (Test 4 repeated, 23 species with 5+ sites, 30 repeats):** 1 site 49%, 2 sites 59%, 3 sites 62%, 4 sites 66%. ~~Paired, 4 vs 1: **+18 points (95% CI +14 to +22), better in 93% of repeats.** The result from Test 4 holds on a larger species set.~~

**Open set (Test 5 repeated):** AUROC 0.50 (top probability), 0.52 (centroid), 0.51 (nearest neighbours). Still chance; more species did not help.

## Test 7: every species we could get from ChiroVox, 102 species (2026-10-25)

**Data:** 888 recordings of **102 species in 27 genera**, 85 sites in Vietnam (534), Malaysia (305) and Indonesia (49): every species with an open real-time recording at 384 or 500 kHz under 8 MB, including those from only one or two sites (`fetch_multisite.py SEA_all 15 1 ...`). Uncertain IDs such as "Emballonura alecto/monticola" are skipped. 31 species have 15 recordings, 19 have only one or two.

| Features | Species (102, chance 1%) | Genus (27) |
|---|---|---|
| Baseline spectrum | 60% (57-64) | 62% |
| **Perch 2.0, time-expanded 12x** | **77% (74-80)** | **90% (87-91)** |

Recording-level, 5-fold grouped by recording; 95% Wilson intervals. Species with a single recording can never be right (they are never in training), so they pull the score down: on the 83 species with 3 or more recordings it is **79% (76-81)**.

Doubling the species from 49 to 102 cost about 6 points of species accuracy and nothing at genus level. Unseen-site numbers are reported on the 49-species set (Test 6), since species from one site can't be tested on a new site.

**Correction (25 Oct 2026, evening):** the 102 "species" in Test 7 included 10 uncertain identifications ("cf." and "sp" labels such as *Rhinolophus cf. pusillus*, 33 recordings) and one species under two spellings (*Rhinolophus pearsoni* / *pearsonii*). With those removed and merged (`tools/clean_set.py`), the set is **91 confirmed species, 855 recordings, 85 sites: 78% species (95% CI 75-81) and 90% genus (87-91)**. The 49-species set behind Tests 6, 8 and 9 had no such labels and is unchanged. The fetcher now skips "cf.", "aff." and "sp" labels.

*(Added 30 December 2026: 91 is not every confirmed species ChiroVox has. The lists we took in October hold 116 names for these three countries, but for Vietnam and Indonesia they were cut to real-time recordings at 384 or 500 kHz. With the full list for Vietnam it is 135. 103 of them have real-time recordings at 384 or 500 kHz. For twelve of the 103 every file was restricted or over 8 MB; Test 10 added three of them.)*

## Test 8: unknown species from measured calls (`tools/measure_set.py`, `tools/open_set_calls.py`) Partly positive

Every recording of the 49-species set measured with WildWard Listen's call code (595 of 595; median of the main bat's best calls). Measured characteristic frequencies match the literature, e.g. *Hipposideros cervinus* 119 kHz, *Rhinolophus affinis* 74 kHz, *Aselliscus stoliczkanus* 129 kHz, with tight spreads in horseshoe and leaf-nosed bats.

**Protocol (stricter than Test 5 for "known"):** leave one species out; every known-species recording is scored against a library rebuilt **without its own site**. Score = distance to the nearest known species, in units of that species' spread.

| Score | Constant-frequency bats (25 hidden in turn) | All species (46) |
|---|---|---|
| Characteristic frequency only | **0.65** | 0.57 |
| Four call measurements | 0.62 | 0.61 |
| Perch embedding, nearest species centroid | 0.62 | 0.61 |

AUROC; 0.5 is chance. Perch scores higher here than in Test 5 (0.52), so part of the gain comes from the protocol (nearest species centroid, site-excluded references), not from the features.

**The useful part: it depends on how distinct the newcomer's frequency is.** Hiding one constant-frequency species at a time (mean AUROC 0.66, 95% CI 0.58-0.73 over species):

- **8 species calling at least 5% away from every other species in the library: mean AUROC 0.84** (e.g. *H. cineraceus* 0.94, *R. marshalli* 0.91, *H. coxi* 0.89, *H. galeritus* 0.87)
- 17 species within 5% of another species: 0.57, near chance (e.g. *R. affinis* 0.35, *H. griffini* 0.28)

**Meaning:** a horseshoe or leaf-nosed bat calling at a frequency that no species in the library uses can be flagged as "unusual, check this". That is how several cryptic Southeast Asian species were first noticed. A newcomer calling close to a known species can't be told apart this way.

**Caveats:** the 5% split was chosen after looking at the results and covers only 8 species, so treat it as a hypothesis to confirm on new data. "Nearest other species" means nearest in our ChiroVox library, not in the real fauna of a site. FM bats (vesper, woolly, tube-nosed) still show nothing useful.

## Test 9: what makes species ID more accurate at new sites? (`tools/accuracy_eval.py`, `tools/augment_windows.py`)

Same 49-species set, recording-level, 5-fold grouped by site (585 test recordings).

| Change | Species at unseen sites |
|---|---|
| Perch 2.0 + logistic regression (current) | 64% |
| + measured call parameters (weight x1, x3, x10) | 63-64% |
| Other classifiers: stronger/weaker regularisation, LDA | 64% |
| SVM (RBF) / k-nearest neighbours | 59% / 56% |
| Training on field-like copies too (fainter, high frequencies faded, noise at 6-20 dB SNR) | 64% |

**Field-like test recordings** (the same degradation applied to the test set): 58.5% trained on clean calls, 59.0% with field-like copies in training. Simulated field conditions cost about 5 points; augmentation wins back half a point. Perch embeddings already tolerate noise well.

**Conclusion: the model is limited by data, not by the classifier.** Nothing we changed on the same recordings moved unseen-site accuracy. The lever is more recordings, which only partners can provide. *(Corrected 30 December 2026: this line said "more sites per species, as Test 4 showed". Test 18 could not confirm that.)*

**What does help in practice: knowing when not to answer.**

| Policy | Share of recordings | Right |
|---|---|---|
| Name the species only at 70%+ confidence | 59% | **80%** |
| Otherwise name the genus, if it is at 70%+ | 23% | **94%** |
| Otherwise "unsure" | 18% | (no claim) |

Wrong answers drop from 36% (always naming a species) to **14%**. On Listen's 48-file test set the same rule named 35 passes to genus, 77% right, where the species guess for those passes was right 46% of the time. Listen now does this ("probably *Hipposideros* (genus)").

## Test 10: more sites from ChiroVox, and how far confidence can be trusted (2026-10-25, night)

**More sites.** `tools/fetch_new_sites.py` added one recording from every site not yet covered for a species (118 recordings, mostly long files the earlier 8 MB limit skipped): 978 recordings of 94 species, **106 sites**. Controlled comparison, the same old-set test recordings, 5-fold by site, 3 repeats: species at unseen sites **57.0% without the new-site recordings, 56.7% with them** (difference -0.3 points, 95% CI -1.4 to +0.8). No gain: the new recordings are spread across about 60 species, roughly two extra each. *(The comparison with Test 4 that stood here is withdrawn, see Test 18.)* More library recordings won't move accuracy much further; field survey data from partners is the next lever.

**Wider region.** Adding 94 recordings from China, Taiwan, India and Bangladesh gives **122 species, 35 genera, 142 sites in seven countries** (1,072 recordings; one of the 122 names is a subspecies, *Hipposideros armiger terasensis*): 72% species and 87% genus. Lower than the 91-species set (78% / 90%) because the extra species mostly have one or two recordings, and a species with a single recording can never be right. The wider set matters for coverage, not accuracy.

**Can it be 99% sure?** At unseen sites (49-species set), species calls made at 95%+ confidence cover 29% of recordings and are right **92%** of the time; genus calls at 99%+ confidence are right **87%**. *(Corrected 30 December 2026: most of that error is the stray space described under Test 6. Repeated with the genus taken from the species name, it is 98%, for a third of the recordings. The next sentence holds for the species.)* The model is overconfident at sites it hasn't heard: its percentages should be read as rankings, not probabilities, until they are calibrated on field data. No honest test here supports "99% accurate".

| Species called when confidence is at least | Share answered | Right |
|---|---|---|
| 50% | 80% | 72% |
| 70% | 59% | 80% |
| 80% | 49% | 85% |
| 90% | 38% | 88% |
| 95% | 29% | 92% |

## Test 11: calibrating Listen's confidence (`tools/calibrate_listen.py`)

Listen's own classifier (Perch + call parameters x3, C=0.05) rebuilt in batlab and scored at unseen sites (49 species, 5-fold by site, 3 shuffles, 1,756 answers):

| Listen showed (raw) | Species: right | | Listen showed (raw) | Genus: right |
|---|---|---|---|---|
| 60% | 60% | | 61% | 69% |
| 81% | 78% | | 82% | 87% |
| 95% | 91% | | 96% | **97%** (half of all recordings) |

Listen's classifier is much better calibrated than the batlab test model of Test 10, slightly overconfident only at the top for species. Training on 3 recordings per species instead made it underconfident.

> **Correction, 30 December 2026.** This was not a survey night. It was a set of 48 ChiroVox library recordings to which we had given night-time file names to test the app, and most of them come from places that are also in the reference library. The numbers stand, the word "survey" does not.

**On a second set of recordings it still ran high.** On Listen's 48-file test set (reference library of 21 species, about 3 calls each) shown 80% was right 62% of the time, shown 94% right 92%. Some test "truth" is file-level (other bats in the background), so this is partly label noise. Library-based calibration can't fix survey conditions, so Listen now:
- applies the calibration only to **lower** a confidence, never to raise it;
- says plainly in the app that confidence ran high on that set;
- **checks itself on each survey**: every time an expert labels a pass, it records whether its earlier suggestion was right, and shows "right for X of N passes" for that survey.

## Test 12: can we tell bats talking from bats navigating? (2026-10-30, `tools/fetch_context.py`, `event_features.py`, `social_test.py`, `silence_control.py`, `social_paired.py`, `social_types.py`) Positive on a small set, negative for call types

ChiroVox tags some recordings with a call type: 84 Distress, 2 Social, about 1,000 Search or Flying. "Talking" below means Distress plus Social. These are bats in the hand or in an enclosure, so this is distress, not everyday social life.

**The trap.** Talking and sonar were mostly recorded on different devices; only the D1000X has both (29 talking, 251 sonar). Across all devices Perch scores AUROC 0.98 and background alone scores 0.97, on species the model never trained on. That is the microphone, not the bat. Inside the one device it still looks strong (Perch 0.90, call shape 0.95), but the background between calls alone scores **0.87**, so those numbers are inflated too and should not be quoted. The first "quiet window" control was no use: in these 2 s recordings the quietest windows still hold calls (median peak 61 dB above the noise floor in talking recordings, 42 in sonar). The working control splices only the gaps between calls, with 13 ms cut either side of anything loud.

**The fair test.** Compare only inside groups of the same species, site, method and device, centre features within each group, and score each species with a model trained on the others. 27 recordings, 11 talking, 9 groups, 9 species. Score = share of talking-sonar pairs where talking scores higher, 0.5 is chance. p-values shuffle labels within groups, 300 times, so 0.003 is the smallest possible.

| Features | Paired score | p |
|---|---|---|
| Call shape (duration, pitch turns, harmonicity, pitch) | **1.00** | 0.003 |
| Perch 2.0 on the loudest windows | **0.95** | 0.003 |
| Control: Perch on the gaps between calls | 0.58 | 0.42 |

Calls separate the labels on unseen species; the background between them does not.

**What differs**, talking vs sonar in the same group: median event about 5x longer (higher in 95% of pairs), more pitch reversals (92%), more harmonic (89%), lower peak frequency, about a third lower (lower in 89%), fewer events per second. Loudness does not explain it (median SNR higher in 58% of pairs, share of loud events 47%). This matches textbook descriptions of social calls, and spectrograms of all 9 groups show it plainly: tidy evenly spaced pulses against long harsh squawks and warbles.

**Call types: negative.** 1,935 loud events of 8 ms or longer from all 82 talking recordings (41 species, 13 genera), clustered on shape, checked for structure against data with each principal component shuffled, and for prediction strength on species-disjoint halves. Only 2 clusters repeat across species (prediction strength 0.76; 3 or more fall to 0.51 and below), and the 2 are not two call types: one is a squawk group (about 133 ms, 30 kHz, harmonic), the other mostly long constant-frequency sonar leaking in (80% Hipposideros and Rhinolophus, confirmed by eye). The squawk group splits no further with confidence (0.62 at 2, under 0.5 above that), and its subgroups mix warbles with noise and sonar. Warbling contours are clearly visible by eye in some species, so this says shape features on this data can't separate them, not that bats have no call types. Perch on single events is untested.

**What this does and doesn't show.** It shows a simple, explainable detector can tell distress calls from sonar on species it never saw, inside one setup. It shows nothing about meaning or language, and the difference is big enough for a person to see, so it isn't a hidden code.

**Caveats:** 27 recordings and 9 species; one device and one recording team (Estók, Görföl, Vuong), three sites in Vietnam; 6 of 9 groups recorded on a single date; 23 of the 50 exact-match recordings (8 of 19 talking) dropped out for lack of clean gaps or loud events; all groups are from enclosures. Detector settings were tuned on this data, and it has never been run on passive survey nights, where talking is rare and false alarms are the real test. The spectrograms stay on our computer and are not in this repo, because ChiroVox audio is CC BY-NC-ND.

## Test 13: does the recording method change what the classifier hears? (2026-11-06, `tools/method_eval.py`) Yes: a library missing a method costs 5 to 18 points

ChiroVox notes how each call was recorded: hand release, hand held, enclosure (flight tent) or free flight. The ChiroVox team pointed out that the same bat calls differently depending on how and where it flies (open space, edge, clutter, in the hand), and that free ID tools ignore this. Set: SEA_wide_clean, 1,072 recordings, 142 sites, 122 species; 553 enclosure, 250 hand release, 177 hand held, 50 free flight. All scores at unseen sites (5-fold by locality), Perch 2.0 + logistic regression as in earlier tests.

**A. Accuracy by how the test recording was made:** hand release 57% (217), hand held 50% (156), enclosure 44% (480), **free flight 4% (28)**. The library is almost all hand and enclosure recordings, and on bats flying free it barely works. Species mixes differ between methods, so A alone doesn't prove the method is the cause; B does that.

**B. The cost of a method missing from the library.** For each test method, one model trains without any recordings of that method; the control model drops exactly as many recordings of each species, taken from that species' other methods. Same test recordings, 3 site shuffles:

| Test method | Library without it | Control | Gap |
|---|---|---|---|
| hand release | 50% | 67% | **+18** |
| enclosure | 43% | 55% | **+12** |
| hand held | 51% | 55% | +5 |
| free flight | 0% | 6% | +6 (tiny, 80 answers) |

A first run used a random control and showed gaps of +7 to +15, but it removed 2 to 3 times fewer recordings of the test species (42% vs 17% for hand release), so it mixed the method effect with less data per species. With the matched control the gaps stay and the biggest grows. Where a species had too few recordings from other methods the control drops fewer, so these gaps are, if anything, slightly generous to the control.

**C. Can the method be read from the sound alone?** Inside one device model (so the microphone can't explain it), unseen sites: M500-384 **89% vs 52%** by always guessing the commoner method (190 recordings, 68 sites); D1000X 74% vs 74% (no better, 3 unbalanced methods); M500 50% vs 63% (worse, 82 recordings). Clear on the one device with two balanced methods, absent on the others.

**What this means.** Recording method changes the calls enough that a library missing a method loses up to 18 points on it. Free-flying bats, what real passive surveys record, scored 4%, but putting free-flying recordings back only lifted that to 6%, so the library mismatch doesn't explain all of it (28 recordings, possibly hard ones; Test 14 has many more). So reference calls need their recording conditions documented, and a tool should know them. WildWard Listen now records habitat, method, microphone height and a note per survey or detector, and writes them into every export; it doesn't use them for identification yet, because training calls with the same fields are needed first. ChiroVox already has the right fields: the ChiroVox paper (Table 1) defines microhabitat as habitat structure (open, semi-cluttered, cluttered). In a 45-record sample, microhabitat was filled in none and habitat in 18 (landscape terms like "Secondary Forest", "cave entrance"). This fits the literature: Surlykke & Moss 2000 and Parsons 1998 found confined or released bats make shorter, higher calls than free-flying ones, and the ChiroVox paper notes nearly 75% of its recordings come from closed spaces or hand-held bats.

**Caveats:** free flight has only 28 test recordings, so its numbers are rough; methods partly go with recording teams, so some of the effect may be team habits (gain settings, distance to the bat) rather than the bat; B's answers repeat over 3 shuffles, about 200 distinct hand-release and 370 enclosure recordings; no habitat field (open/edge/clutter) could be tested, since ChiroVox rarely records it.

## Test 14: Bulgaria to Hungary, a model trained in one country used in another (2026-11-06, `tools/fetch_europe.py`, `tools/cross_country.py`)

First European test. ChiroVox has 333 Hungarian recordings (25 species, nearly all by Estók Péter on a Pettersson D500X, mostly free-flying bats) and 570 Bulgarian ones (24 species, three teams on M500, AudioMoth and Anabat Swift, all free-flying). Sample: up to 10 recordings per species and country (20 for *Barbastella barbastellus* in Hungary, from a first run with a higher limit), spread over sites; 197 Hungarian (25 species, 29 sites as 0.1 degree cells) and 177 Bulgarian (7 sites), 1.0 GB. Perch 2.0 + logistic regression, one answer per recording.

| Setup | Species | Genus | Recordings |
|---|---|---|---|
| Train Bulgaria, test Hungary (19 shared species) | **38%** | 57% | 159 |
| of which horseshoe bats (CF) | 70% | 100% | 20 |
| of which FM / QCF bats | 33% | 51% | 139 |
| Hungary only, unseen Hungarian sites (25 species) | 43% | 64% | 197 |
| Hungary + Bulgaria, unseen Hungarian sites | **49%** | 65% | 197 |
| same, 19 shared species: Hungary only vs + Bulgaria | 48% vs **55%** | 67% vs 67% | 159 |

**What it shows.**
- A foreign library alone is weak (38%), but **added to home data it helps**: +6 points overall, +7 on shared species, and answers given with 70%+ confidence were right 68% of the time instead of 59%. Shared reference libraries across countries are worth building.
- **Call type decides how well it travels**, as the ChiroVox paper predicts: horseshoe bats (constant frequency) 70% species and 100% genus; FM and QCF bats 33%.
- **Recording method again** (Test 13): the Bulgarian library is all free-flying, and Hungarian free-flying recordings scored 39%, hand release 29%, hand held 10% (106, 28 and 10 recordings).
- Per species it ranges from 10/10 (*Pipistrellus pipistrellus*, *Rhinolophus hipposideros*) and 9/10 (*Hypsugo savii*) to 0 (*Barbastella*, *Plecotus auritus*, *Eptesicus serotinus*, *Myotis daubentonii*).
- **Detector artifact:** all 20 Hungarian *Barbastella* were called *R. hipposideros*, and *R. hipposideros* also absorbed *Plecotus* and *Nyctalus* errors. In the Bulgarian set *R. hipposideros* is the one species recorded mostly on an Anabat Swift (8 of 10), so it likely became the "unfamiliar microphone" class. Not proven, but it matches Test 12's device warning: one species per device in a library teaches the model the device. With 10 *Barbastella* like the other species, the 38% would be about 40%.

**Caveats:** about 8 recordings per species per country; Hungary is essentially one recordist and one detector, so "unseen sites" there still share hands and microphone, and its 43% is if anything optimistic for other Hungarian teams; Bulgaria has only 7 sites; no confidence calibration or genus fallback applied here (Listen uses both).

## Test 15: does it help to tell the classifier how a recording was made? (2026-11-19, `tools/context_eval.py`) Negative: no gain from the sound, under one point from the species mix

Test 13 showed that the recording method changes the calls. The ChiroVox team's idea goes one step further: let the user enter the recording circumstances, and let the program use them. This test tries the simplest versions of that, with the method field ChiroVox already has (free flight, hand release, hand held, enclosure, other). Same Perch 2.0 + logistic regression as before, unseen sites (5-fold by locality, 3 site shuffles), one answer per recording.

Three ways to use the method:
- **centre**: subtract the average embedding of the recording's method, learned on the training fold, so what all calls of one method share (room echo, distance, gain) is removed before classifying;
- **weight**: when naming a recording of one method, reference calls of the same method count three times;
- **prior**: the method is an extra input column. A linear model can only turn that into "which species are usual for this method", so this one measures the species mix, not the sound.

Control for each: the same procedure with the method labels shuffled between recordings. A gain the shuffled labels also give is not about the method.

**Europe (Hungary and Bulgaria), 339 recordings scored, 28 species, 36 sites** (227 free flight, 44 other, 35 hand release, 18 hand held, 15 enclosure):

| Variant | Species right | Change vs base (95% CI) | Same with shuffled labels |
|---|---|---|---|
| Base (method not used) | 51.1% | | |
| Centre | 50.3% | -0.8 (-2.9 to +1.3) | +0.1 (-1.1 to +1.3) |
| Weight | 50.5% | -0.6 (-1.4 to +0.1) | -0.8 (-1.9 to +0.2) |
| Prior | 51.0% | -0.1 (-0.8 to +0.5) | +0.2 (-0.5 to +0.9) |

**Nothing moved in Europe.** Every change is inside one point, every interval includes zero, and the shuffled labels do the same. By method: free flight 52% with or without (227 recordings); hand release 41% base, 35% centred (35 recordings, interval -15 to +2); enclosure fell from 42% to 22% when centred, but that is 15 recordings with a centre learned from about a dozen, so it shows the risk of the trick on a rare method more than anything else.

**Southeast Asia (SEA_wide_clean), 983 recordings scored, 122 species, 142 sites** (513 enclosure, 237 hand release, 168 hand held, 37 other, 28 free flight). This set has far more variety in method than the European one:

| Variant | Species right | Change vs base (95% CI) | Same with shuffled labels |
|---|---|---|---|
| Base (method not used) | 47.8% | | |
| Centre | 48.1% | +0.2 (-0.7 to +1.1) | +0.1 (-0.5 to +0.7) |
| Weight | 47.8% | -0.1 (-0.6 to +0.5) | +0.2 (-0.3 to +0.7) |
| Prior | 48.7% | **+0.8 (+0.4 to +1.3)** | +0.2 (-0.3 to +0.7) |

The two variants that use the method to treat the sound differently (centre, weight) do nothing here either. The prior gains 0.8 points, and its shuffled control does not, so that small gain is real. But it is the species mix: in this library some species were only ever recorded one way, and the model learns that. On a survey night every recording has the same method, so that gain would not carry over. Free-flying recordings stay at 5 to 8% whatever is done (28 recordings).

**What this means.** Knowing the method does not help when it is bolted on to a library that was not built for it. Two thirds of the European set is one method (free flight), and half of the Southeast Asian set another (enclosure), methods go with recordists and detectors, and the method field says nothing about open space or clutter, which is what the idea is really about. So Test 13 and Test 15 together say: the method matters (a library missing one loses 5 to 18 points), but a label alone does not buy that back. It needs reference calls recorded on purpose in each condition, with the conditions written down the same way every time. That is what the conditions form in WildWard Listen is for, and it is why Listen still does not use the conditions for identification.

**Caveats:** small set (about 8 recordings per species and country); only the recording method was tested, not habitat or clutter, because ChiroVox rarely has those filled in; only three simple linear ways were tried, a model trained with the conditions as an input from the start could behave differently; the Southeast Asian base is 48% here because this is the wider 122-species set (Test 10); the 51% European base is a little higher than Test 14's 49% because both countries are in training and test here.

## Test 16: which species hold up at a new site, and does "answer only when sure" help? (2026-11-25, `tools/per_species.py`)

Asked by Smilla Emneryd on the WILDLABS thread: the overall drop at unseen sites (83% to about 63% on the same 49 species) says little to someone with a new survey; what matters is which species fall, and whether the tool can tell when not to answer. Both were sitting in data already on disk.

Set: the 49-species set of Test 6 (595 recordings, 85 sites). Unseen sites as before (5 folds grouped by site), repeated 5 times with the sites reshuffled, one answer per recording. 590 recordings of 47 species were scored at least once (the species must also be in the training fold; 585 in the first split), 2,932 answers in all. Two models on the same splits:
- **Perch test model** (the one behind the published 63%): 65% species, 86% genus here. A little above the published figure because the folds are cut on recordings here and on windows there.
- **Listen's own classifier** as rebuilt in Test 11 (Perch plus measured call parameters): 63% species, 86% genus. This is what a user of the app gets, so the table below is this one. The Perch test model gives the same picture (`results/per_species_SEA_full.json` has both).

**Per species, Listen's classifier, unseen sites.** (The intervals were added on 30 December 2026: Wilson, 95%, counted over recordings. Many of these "unseen" sites lie next door to a known one. What is left at really new places stands below the table.) "When sure" means a shown confidence of 0.63 or more, the level at which it answers half of all recordings.

| Species | Recordings | Species right | 95% interval | Genus right | When sure: answers | When sure: right | Mostly mistaken for |
|---|---|---|---|---|---|---|---|
| *Glischropus tylopus* | 8 | 2% | 0 to 36% | 2% | 20% | 12% | *Myotis muricola* |
| *Tylonycteris pachypus* | 6 | 7% | 1 to 47% | 0% | 23% | 0% | *Myotis ridleyi* |
| *Kerivoula hardwickii* | 14 | 7% | 1 to 31% | 86% | 13% | 0% | *Kerivoula papillosa* |
| *Pipistrellus javanicus* | 15 | 32% | 14 to 57% | 39% | 49% | 35% | *Scotophilus heathii* |
| *Kerivoula pellucida* | 15 | 33% | 15 to 58% | 93% | 7% | 80% | *Kerivoula hardwickii* |
| *Hipposideros coxi* | 14 | 34% | 15 to 60% | 73% | 29% | 75% | *Hipposideros diadema* |
| *Hipposideros kunzi* | 7 | 39% | 14 to 72% | 100% | 32% | 44% | *Hipposideros gentilis* |
| *Miniopterus australis* | 15 | 40% | 20 to 64% | 79% | 11% | 62% | *Miniopterus pusillus* |
| *Murina cyclotis* | 15 | 40% | 20 to 64% | 87% | 32% | 54% | *Murina annamitica* |
| *Hipposideros cervinus* | 15 | 43% | 22 to 67% | 99% | 25% | 84% | *Hipposideros galeritus* |
| *Pipistrellus coromandra* | 13 | 46% | 23 to 71% | 51% | 25% | 62% | *Glischropus tylopus* |
| *Hipposideros galeritus* | 15 | 49% | 27 to 72% | 100% | 55% | 51% | *Hipposideros cervinus* |
| *Miniopterus magnater* | 2 | 50% | 9 to 91% | 50% | 40% | 0% | *Pipistrellus javanicus* |
| *Myotis muricola* | 15 | 51% | 28 to 73% | 77% | 43% | 56% | *Myotis ridleyi* |
| *Hipposideros bicolor* | 15 | 53% | 30 to 75% | 93% | 37% | 54% | *Hipposideros kunzi* |
| *Miniopterus pusillus* | 5 | 55% | 20 to 86% | 100% | 80% | 56% | *Miniopterus australis* |
| *Aselliscus stoliczkanus* | 15 | 56% | 32 to 77% | 36% | 32% | 62% | *Hipposideros cineraceus* |
| *Rhinolophus thomasi* | 15 | 57% | 33 to 78% | 96% | 36% | 96% | *Rhinolophus affinis* |
| *Murina feae* | 10 | 58% | 30 to 82% | 86% | 34% | 65% | *Murina cyclotis* |
| *Rhinolophus borneensis* | 15 | 59% | 35 to 79% | 80% | 67% | 82% | *Hipposideros cervinus* |
| *Rhinolophus pusillus* | 15 | 59% | 35 to 79% | 93% | 73% | 65% | *Rhinolophus lepidus* |
| *Hipposideros diadema* | 15 | 64% | 39 to 83% | 93% | 49% | 73% | *Hipposideros armiger* |
| *Hipposideros larvatus* | 15 | 64% | 39 to 83% | 99% | 65% | 71% | *Hipposideros galeritus* |
| *Kerivoula papillosa* | 15 | 64% | 39 to 83% | 85% | 40% | 90% | *Kerivoula hardwickii* |
| *Myotis ridleyi* | 5 | 64% | 26 to 90% | 100% | 8% | 50% | *Myotis muricola* |
| *Rhinolophus affinis* | 15 | 67% | 42 to 85% | 100% | 35% | 96% | *Rhinolophus creaghi* |
| *Rhinolophus rex* | 9 | 67% | 35 to 88% | 100% | 56% | 80% | *Rhinolophus philippinensis* |
| *Murina annamitica* | 13 | 68% | 41 to 86% | 92% | 42% | 85% | *Kerivoula papillosa* |
| *Hipposideros cineraceus* | 15 | 69% | 44 to 87% | 100% | 39% | 100% | *Aselliscus stoliczkanus* |
| *Hipposideros gentilis* | 15 | 71% | 45 to 87% | 83% | 53% | 78% | *Aselliscus stoliczkanus* |
| *Hipposideros dyacorum* | 15 | 72% | 47 to 88% | 87% | 55% | 100% | *Kerivoula pellucida* |
| *Scotophilus kuhlii* | 15 | 73% | 48 to 89% | 87% | 80% | 80% | *Scotophilus heathii* |
| *Hipposideros armiger* | 15 | 75% | 49 to 90% | 100% | 53% | 88% | *Hipposideros diadema* |
| *Rhinolophus siamensis* | 8 | 75% | 41 to 93% | 100% | 28% | 100% | *Rhinolophus creaghi* |
| *Myotis alticraniatus* | 9 | 78% | 45 to 94% | 80% | 38% | 100% | *Kerivoula hardwickii* |
| *Rhinolophus chaseni* | 6 | 83% | 44 to 97% | 100% | 50% | 100% | *Rhinolophus borneensis* |
| *Myotis horsfieldii* | 15 | 84% | 59 to 95% | 88% | 76% | 98% | *Tylonycteris pachypus* |
| *Rhinolophus philippinensis* | 15 | 87% | 62 to 96% | 100% | 76% | 82% | *Rhinolophus rex* |
| *Scotophilus heathii* | 15 | 87% | 62 to 96% | 88% | 73% | 98% | *Pipistrellus javanicus* |
| *Megaderma spasma* | 9 | 89% | 57 to 98% | 89% | 78% | 100% | *Miniopterus australis* |
| *Harpiocephalus harpia* | 12 | 90% | 63 to 98% | 90% | 57% | 100% | *Myotis muricola* |
| *Rhinolophus microglobosus* | 12 | 92% | 65 to 99% | 98% | 68% | 100% | *Hipposideros cineraceus* |
| *Rhinolophus creaghi* | 15 | 92% | 68 to 98% | 100% | 55% | 100% | *Rhinolophus affinis* |
| *Rhinolophus pearsonii* | 15 | 92% | 68 to 98% | 93% | 85% | 100% | *Hipposideros cineraceus* |
| *Hipposideros griffini* | 15 | 99% | 78 to 100% | 100% | 97% | 100% | *Hipposideros armiger* |
| *Rhinolophus malayanus* | 15 | 100% | 80 to 100% | 100% | 93% | 100% |  |
| *Rhinolophus marshalli* | 8 | 100% | 68 to 100% | 100% | 93% | 100% |  |

Of the 41 species with 8 or more recordings: 11 are right 80% of the time or more, 20 between 50 and 80%, 10 below 50%.

- **Three are almost never right:** *Glischropus tylopus*, *Tylonycteris pachypus* and *Kerivoula hardwickii* (2 to 7%). The first two also get the wrong genus (they go to *Myotis*); *K. hardwickii* goes to *K. papillosa*, so at least the genus holds (86%).
- **Mostly it is pairs inside one genus that swap:** *Hipposideros galeritus* and *H. cervinus*, *Miniopterus australis* and *M. pusillus*, the three *Kerivoula*, *Murina cyclotis* and *M. annamitica*. That is why the genus is right for 80% or more in 34 of the 41 species. Genus below 50% only for *Glischropus tylopus*, *Pipistrellus javanicus* and *Aselliscus stoliczkanus* (which goes to *Hipposideros*, its own family).
- **Constant-frequency callers travel best, as in Test 14:** *Rhinolophus* averages 79%, *Hipposideros* 63%, all other genera 55%.

**Answer only when sure (risk-coverage).** Recordings sorted by shown confidence, most confident first; the tool answers only the top share.

| Share answered | Listen: species right | from confidence | Listen: genus right | from confidence | Perch model: species | Perch model: genus |
|---|---|---|---|---|---|---|
| 100% | 63% | 0.08 | 86% | 0.22 | 65% | 86% |
| 90% | 68% | 0.30 | 89% | 0.48 | 69% | 90% |
| 80% | 71% | 0.39 | 93% | 0.61 | 73% | 93% |
| 70% | 74% | 0.47 | 95% | 0.76 | 77% | 95% |
| 60% | 78% | 0.55 | 96% | 0.85 | 79% | 96% |
| 50% | 82% | 0.63 | 98% | 0.90 | 81% | 97% |
| 40% | 86% | 0.73 | 99% | 0.94 | 85% | 98% |
| 30% | 89% | 0.82 | 99% | 0.96 | 88% | 99% |
| 20% | 93% | 0.88 | 98% | 0.98 | 89% | 98% |

![Risk-coverage curves](figures/risk_coverage_SEA_full.png)

So the confidence carries real information at new sites: answering half the recordings lifts Listen's species answers from 63% to 82% and genus from 86% to 98%, and its most confident fifth is right 93% of the time.

**But the cutoff does not protect every species.** It helps on average, and it mostly silences the three hopeless species (they are answered for 13 to 23% of their recordings), but the few answers that get through for them are still wrong. And some species stay confidently wrong: *Pipistrellus javanicus* is still answered half the time and right 35% of that; *Hipposideros galeritus* is answered 55% of the time and right 51%; *Rhinolophus pusillus* 73% and 65%. A threshold alone would let those through. A user needs both things: a confidence cutoff, and a per-species list of "check these by hand whatever the tool says".

**What this means for Listen.** Listen already shows a calibrated confidence, falls back to the genus, and counts on each survey how often its suggestions were right (Test 11). It does not have a per-species warning. This test says that would be worth having, built from exactly this kind of table for the user's own reference library.

**Caveats:** at most 15 recordings per species, so a single species' figure is rough (about plus or minus 25 points) and the order in the middle of the table means little; the five repeats reuse the same recordings, so the 2,932 answers are not independent; these are clean library recordings, and on a second set of 48 library recordings the confidence ran high (Test 11; an earlier version of this line called that set a real survey night, which it was not), so the confidence levels in the curve will not carry over as they are; and none of this helps with a species the library does not hold at all, which still gets a known species' name (Tests 5 and 8).

**Added 30 December 2026: how sure is each line of that table?** (`tools/per_species_ci.py`, asked by Smilla Emneryd). Wilson 95% intervals, counting recordings and not answers, because the five repeats reuse the same recordings. The typical interval is 41 points wide. Of the 41 species with eight or more recordings:
- **11 are clearly right more often than not** (whole interval above 50%): *Rhinolophus malayanus, marshalli, pearsonii, creaghi, microglobosus, philippinensis, Hipposideros griffini, Harpiocephalus harpia, Megaderma spasma, Scotophilus heathii, Myotis horsfieldii*.
- **2 are clearly wrong more often than not:** *Glischropus tylopus, Kerivoula hardwickii*.
- **For the other 28 the data cannot tell.** The order in the middle of the table is not a ranking.

Do the species that stay confidently wrong share a genus? More than chance: grouped by the species Listen names, the genus explains 47% of the spread in confident mistakes, against 25% when genera are shuffled (p = 0.03, 43 species; a hint, not proof). Confident suggestions of *Pipistrellus* and *Miniopterus* are wrong about half the time, of *Rhinolophus* about 6% of the time. Inside *Hipposideros* it depends on the species: *H. cervinus* and *H. galeritus* are wrong about half the time, *H. griffini* never in 15 recordings. A "check by hand" note could start from the genus and be replaced by the species' own record once there is one.

**The same at places that are really new** (added 30 December 2026, `tools/per_species_new_places.py`). The table above comes from the split by place name, where many "unseen" sites lie next door to a known one (Test 18). With the finished program and at least 5 km between the test and every training place, 488 recordings of 38 species can be tested, 35 species with eight or more recordings:
- **Do not use the 11 species above as a list to trust.** Five of them were recorded at one place only and cannot be tested (*R. malayanus, creaghi, microglobosus, H. griffini, S. heathii*), and *R. philippinensis* falls from 87% to 22%.
- 7 species are clearly right more often than not: *Rhinolophus marshalli, pearsonii, pusillus, Myotis horsfieldii, alticraniatus, Harpiocephalus harpia, Megaderma spasma*. 9 are clearly wrong more often than not: *Aselliscus stoliczkanus, Glischropus tylopus, Hipposideros bicolor, cineraceus, gentilis, Miniopterus australis, Pipistrellus javanicus, Rhinolophus borneensis, philippinensis*. For 19 the data cannot tell. The intervals count recordings, but 24 of these 35 species come from two or three places only, so they are still too narrow.
- "Answer only when sure" helps less: the surer half of the answers is right 62% of the time (82% above), the surest third 68% (87%).
- The genus pattern points the same way and is weaker: it explains 49% of the spread, shuffled 31% (p = 0.06, 32 species). Confident suggestions of *Miniopterus* were wrong every time (9 recordings), of *Pipistrellus* 69% of the time (18), of *Hipposideros* 41% (95), of *Rhinolophus* 23% (80), of *Myotis* 10% (29).

## Test 17: the first real evenings (30 December 2026, rules in [PROTOCOL_JAMBI.md](PROTOCOL_JAMBI.md); `tools/jambi_passes.py`, `jambi_test.py`, `jambi_rivals.py`, `jambi_rivals_bat.py`)

**Recordings.** 106 recordings, 45.3 hours of evenings at three oil palm plantation sites in Jambi, Sumatra, by Kevin Darras and colleagues, with 3,971 marks by Ellena Yusti, Ilham and Kevin Darras, checked by Joe Chun-Chia Huang ([Darras et al. 2021](https://doi.org/10.1002/ece3.8356), CC BY). Listen had never seen anything like them: everything before was library recordings, and those from Southeast Asia nearly all of caught bats.

**In short**
1. **It finds the bats.** 97.2% (96.5 to 97.9) of 3,357 bat marks have a Listen pass at the same moment and at the right pitch. In time alone it is 99.9%.
2. **It also finds a lot that is no bat.** 46,508 passes in 45 hours, and 57% of them carry no expert mark. We looked at 100 random ones of those as pictures: 82 are insects or noise, 14 look like bats that nobody marked, 4 are unclear. The looking was done by an AI, not by a bat expert (`tools/look_at_unmarked.py`, `results/unmarked_look.json`).
3. **It learns from a few answers.** With ten named passes of each of five kinds, from two sites, it sorts the third site right in 70% of the cases (61 to 77). Guessing gives 20 to 25%.
4. **But the plain pitch does that at least as well** (73%). By our own rules that is the headline of this part.
5. **Bat or not a bat** it learns better than the pitch: after 25 answers a marked bat is ranked above one of the others in 88% of the cases, with the pitch alone in 76%, with all measurements in 82%.

### Part 1: does it find the bats?

| Marks | Number | Found in time | Found at the right pitch | 95% interval |
|---|---|---|---|---|
| All bats | 3,357 | 99.9% | **97.2%** | 96.5-97.9 |
| "C bat call" | 1,155 | 100% | 97.0% | 95.8-98.1 |
| *Pipistrellus stenopterus* | 1,120 | 99.7% | 98.1% | 97.1-99.0 |
| "B bat call" | 971 | 99.9% | 97.1% | 95.8-98.4 |
| *Rhinolophus sedulus* | 94 | 100% | 92.6% | 90.2-100 |

Counted are marks of 0.3 seconds or longer that are not marked uncertain, and *R. sedulus* of any length, as the rules say. The other 257 of the 3,614 bat marks are left out (231 shorter, 26 uncertain); with them it is 96.7%. 17 marks of other bats are in the total and not in the table; 13 of them were found at the right pitch. By recorder: 97.5% on the unattended recorders, 96.5% in the point counts.

**How hard is that?** Not as hard as it sounds. Listen's passes cover 44% of these evenings, so a mark put down at a random moment would still count as found at the right pitch in 61% of the cases. 97% is far above that, but it is not 97% against zero.

**The measured pitch.** In passes that lie under marks of one kind, the characteristic frequency Listen measures is inside the expert's box (3 kHz margin) in 88 to 93% of the cases, and in 95 to 98% where Listen itself calls the calls clear. The exception is the rare *R. sedulus* (164 passes): 44%, because louder animals call over its faint 65 kHz tone and Listen gives one answer per pass.

### Part 2: does it learn from a few labels?

Five kinds: *P. stenopterus*, *R. sedulus*, the sound types B and C, and insects. Train on two sites, test on the third, 20 draws. Mean over the kinds of the share right.

| Labels per kind | Listen | All measurements, best of five simple methods | **Pitch alone, best of five simple methods** |
|---|---|---|---|
| 5 | 67% | 68% | **72%** |
| 10 | **70%** (61-77) | 70% | **73%** |
| 40 | 72% | 72% | 71% |

- **How the first reading was wrong.** The rules asked for a comparison with "call frequency alone, the simple rule a person would use". Our script gave the pitch to the same strongly restrained classifier that Listen uses, which cannot bend one number into five kinds. It got 39%, and Listen looked 31 points better. Before believing that, we gave the pitch five ordinary methods (`tools/jambi_rivals.py`): the nearest known calls, the nearest average, bell curves, a free regression, a forest. The best one is as good as Listen. That is what counts.
- **The second version the rules ask for.** When a pass has to match the mark in time and in pitch, Listen gets 74% and the plain pitch 83%, better at all three sites (`tools/jambi_rivals.py freq`). Such a match throws out the passes whose pitch was measured wrongly, so it favours the pitch, as the rules said in advance. The result above, matched by time only, stays the main one.
- Where Listen shows 70% or more, it is right in 79% of the cases.
- The most common mistake is B taken for *P. stenopterus* and the other way round. Their pitch overlaps.
- Left out: passes with marks of several kinds (4,164) and passes less than half covered (694).

### Part 3: bat or not?

| Answers given | Listen | All measurements, best of four simple methods | Pitch alone, best of four |
|---|---|---|---|
| 10 | 0.82 | 0.77 | 0.74 |
| 25 | **0.88** | 0.82 | 0.76 |
| 50 | 0.89 | 0.85 | 0.76 |
| 100 | 0.90 | 0.87 | 0.77 |

The chance that a marked bat pass is ranked above one of the others. An unmarked pass can be a bat nobody marked, so these are lower limits. The simple methods got the same fair chance as in part 2 (`tools/jambi_rivals_bat.py`), and here Listen stays ahead of all of them, at every number of answers.

### What we repaired because of these evenings
- **Echoes counted as calls.** In 1,792 marked bat passes it had counted typically 2.2 times as many calls as after the repair, and the typical call length went from 4.7 to 13.8 ms. Library recordings had hidden this. Nobody has counted calls by hand yet.
- **Hiss first.** Passes without a clear call used to come first in the review, because Listen is least sure about them. Now they come last. "No clear call" alone already sets apart 62 to 69% of what has no bat mark, and 11 to 17% of the marked bats.
- The numbers above are from the program as it was before these repairs. With the repaired measurements part 2 stays the same (70%).

**Limits.** Three sites inside one oil palm plantation, on the same river and at least 600 m apart, so the third site is next door and not a new place in the sense of Test 18. Ten evenings in May 2019 (one of them incomplete), one kind of recorder, nothing above 96 kHz. B and C are sound types, not species. The experts' boxes are wide (typically 15 kHz, and we add 3 kHz on each side), so "the right pitch" is a mild test. A small trial on 18 of these recordings came before the rules, see there; without those files part 2 gives 72% instead of 70%.

## Test 18: Tests 4 and 6 again, without their two mistakes (30 December 2026, `tools/retest_sites.py`)

The same library set as Test 6, downloaded again: 590 recordings, 47 species, 85 place names. Two questions, both answered wrongly or too kindly before.

**A. How good is it at a place that is really new?** Test 6 kept place *names* out of the training, but many names lie next to each other: two caves in the same hill count as two sites. Here every group of names within 5 km of each other is one place. That leaves 15 places. Five repeats of five folds, 95% intervals over recordings.

| What the test recordings are | Recordings | Listen: species | Listen: genus | Perch alone: species | genus |
|---|---|---|---|---|---|
| Any place, also places used in training | 590 | 82% (79-85) | 92% (90-94) | 82% (79-85) | 92% (90-94) |
| Another place name (as in Test 6) | 590 | 62% (59-65) | 84% (81-86) | 60% (57-64) | 82% (80-85) |
| **Another place, 5 km or more away** (38 species) | 488 | **45% (41-49)** | **81% (77-84)** | 43% (39-47) | 80% (77-83) |

By distance to the nearest training recording of the same species (Listen, the split by place name from the second row). The five repeats split differently, so a recording can count in more than one line:

| Distance | Right species | Recordings |
|---|---|---|
| under 1 km | 78% | 173 |
| 1 to 5 km | 64% | 171 |
| 5 to 100 km | 63% | 169 |
| over 100 km | 40% | 211 |

**So the 63% of Test 6 is not the number to expect somewhere new.** For the species it is about 45%, and it falls most when the nearest known recording of that species is more than 100 km away. The 5 km row covers 38 of the 47 species, because each of the other nine was recorded at one place only. Those nine are easy (right 86% of the time in Test 16, the other 38 species 59%), so about 4 to 5 of the 17 points of the fall come from leaving them out. The genus holds much better, around 80%; always answering *Hipposideros* would give 31%. Guessing the species would give 2%. This is why Listen is built around the user's own recordings and not around a ready-made model.

**B. Are recordings from several places better than the same number from one place?** Test 4 said yes, by 16 to 18 points, but with one site it trained on fewer recordings than with four. Repeated with 2 or 3 *different* recordings per species either way, tested at yet another place, 200 draws:

| Recordings per species | Species | All from one place | From as many places | Difference (range over draws) |
|---|---|---|---|---|
| 2 | 27 | 48% | 48% | -1 point (-17 to +15) |
| 3 | 11 | 72% | 69% | -3 points (-26 to +15) |

**No gain can be seen.** With so few recordings per species the test is weak, so this does not show that variety is useless. The +16 and +18 points mixed more places with more recordings, so they are no evidence for variety, and we take the claim back. With the amounts made equal but the place names of October kept, two names still beat one by 7 points (2 recordings per species, 44 species, 95% interval over species 3 to 11), and about three quarters of that comes from cases where the second name lies within 5 km of the test place. With such neighbours joined, as in the table, nothing is left (-1 point, -4 to +2 over species; both from `tools/retest_sites.py one_at_a_time`). So what helped was mostly a known place next door and not variety.

**Caveats:**
- **Few places.** There are only 15, and three of them hold 274 of the 488 recordings scored at new places. The intervals in the table count recordings. Drawn over places, as in `tools/better_names.py`, they are wider: 39 to 54% for the species and 74 to 86% for the genus. A single new place can be further off: the 15 ran from 0% (3 recordings) to 75% (29 recordings) right species.
- **What "places used in training" means.** In the first row, 64% of the test recordings have a recording of the same species, place and date in the training. It is the situation of a user who has already named part of a survey, not of someone who starts a new one. Where the place is known but no recording of that species from that day is in the training, 75% are right (231 recordings).
- **How places are joined.** Names are joined in chains, and a name like "cave" can stand for several caves, so one group can hold places more than 5 km apart. The widest is 62 km across. That makes the test harder, not easier.
- **The recordings** are the same ones as in October, checked by ChiroVox number: 590 of the 595. The five missing ones belong to two species that came from one place each (*R. lepidus*, *R. stheno*). The number, species and place group of all 590 are in `results/recordings_test18.csv`. Library recordings only.
- **The call measurements** behind the Listen rows are from before the constant-tone repair of the same afternoon; repeated with fixed folds, the row for new places gives 45.2% species and 81.1% genus with those, and 45.1% and 81.1% with the repaired ones.

## Test 19: can the species be named better at a new place? (30 December 2026, rules in [PROTOCOL_BETTER.md](PROTOCOL_BETTER.md); `tools/better_inputs.py`, `tools/better_names.py`) Negative

48 recipes: four versions of the sound (as it is and slowed 12 times, noise removed and slowed 12 times, noise removed and slowed 24 times, the average of the last two), three ways to read the numbers out of Perch, four classifiers. In every one of 25 folds the recipes compete inside the training places only; the winner then sees the test places once.

| | Species at new places | 95% over recordings | over places | Genus |
|---|---|---|---|---|
| Listen as it is | 45.1% | 41-49 | 39-54 | 81.1% |
| The winner of each fold | 44.2% | 41-48 | 38-54 | 81.6% |
| Difference | -0.9 points | -3.3 to +1.4 | -2.9 to +2.2 | +0.5 |

**No gain, so Listen stays as it is.** Looking back, the best single recipe (noise removed, slowed 24 times, differences between places weakened) reaches 47.8%. Picking it after seeing this table and writing 48% everywhere is what the rules are there to prevent: the choice made without the test places did not find it. The winners inside the training places also showed far too much confidence somewhere new (of the fifth they were surest about, 58% were right, against 77% for Listen as it is).

What limits the number is not the recipe. It is that a library from other places knows the bats of this place only so well. See Test 21 for what helps.

## Test 20: is it a bat at all? (30 December 2026, rules in [PROTOCOL_BETTER.md](PROTOCOL_BETTER.md); `tools/is_it_a_bat.py`)

About half of what Listen finds on a real evening is no bat. Can a small ready-made filter, trained on the expert marks of Test 17, set some of that aside before the user has named anything? It learns from 4,000 passes of two plantation sites and is tested on 2,000 passes of the third, and on 741 passes with clean calls from the library: 47 species, nearly all from other countries (23 of the 590 recordings are from Indonesia too), other recorders, 250 to 500 kHz.

| The site it had never heard | Marked bats that stay | Others set aside | Library passes that stay |
|---|---|---|---|
| BP1 | 95.6% | **38.8%** | **93.1%** |
| BP2 | 98.0% | **30.8%** | 99.6% |
| BP3 | 98.5% | **31.0%** | 97.3% |
| *Needed at every site* | *95%* | *40%* | *97%* |

**It does not go into Listen.** Bold is what missed the mark: too little is set aside at all three sites, and at one of them the filter also throws out library bats. Trained on all three sites it loses 3.5% of the library passes, and not evenly: about one in six of *Scotophilus* and *Pipistrellus*, 8% of *Myotis*, 4 of 9 *Megaderma*, close to none of the other nine genera.

What it did set aside was mostly right. Of 925 passes without any expert mark in that pile we looked at 100 random ones as pictures: 2 look like bat calls, 3 are unclear, 95 are insects or noise. The looking was done by an AI, not by a bat expert (`tools/look_at_unmarked.py`, `results/unmarked_look.json`).

So for now the user stays the filter: after 25 answers "bat" or "not a bat" Listen ranks a bat above something else in 88% of the cases (Test 17, part 3), and that knowledge comes from the user's own place.

## Test 21: how good is Listen at a new place once its user has named a few bats there? (30 December 2026, rules in [PROTOCOL_BETTER.md](PROTOCOL_BETTER.md); `tools/name_a_few.py`)

Tests 18 and 19 ask what the program can do alone. This one asks what it is made for. Every place of Test 18 is the new place once; the library is everything from the other places; the user names 0 to 3 recordings of each species with at least four recordings there; the rest is the test.

| Named recordings per species | Right at the first try | Among the first three | Right, test from another day | Among three, another day | The same answers without a library |
|---|---|---|---|---|---|
| 0 | 31% (24-49) | 57% | 26% | 54% | - |
| 1 | 60% (56-69) | 87% | 50% | 84% | 69% |
| 2 | 72% (67-80) | 92% | 63% | 90% | 79% |
| 3 | 79% (74-86) | 95% | 69% | 93% | 82% |

In brackets: 95% intervals over places. 435 recordings, 44 species, 11 places; "another day": 292 recordings that were made on another day than every named recording of their species.

**It learns fast.** Before any answer it is right in about three of ten cases, partly because 28% of the test recordings belong to species the library does not hold. After three named recordings of each species it is right in about eight of ten, and nearly always the right one is among the three it offers.

**Limits.** 44 species at 11 places, library recordings, nearly all of caught bats. Every species of the place gets named here; a real survey also holds bats nobody has named yet, see Tests 22 and 23. Recordings of one evening can be the same animal, so the rows for "another day" are the more careful ones.

## Tests 22 and 23: how much weight should the user's own answers get? (30 December 2026, `tools/trust_the_user.py`, `tools/newcomer_button.py`)

In Test 21 the few answers alone did better than the same answers together with the library. So Listen trusted its user too little. In these two tests a random third of the species at a place has not been named yet, as in a real survey. The best setting for each place is chosen on the other places.

**Test 22: not adopted.** Making a bat 30 times more likely once it was named here brought +5.7 points (3.5 to 10.9 over places) for the first suggestion. But a bat not named yet was then among the three suggestions in 29 to 31% of the cases instead of 52 to 55%. Our rule allowed a loss of 5 points at most. A program that hides the newcomer is the wrong program for a survey.

**Test 23: adopted.** A bat named here becomes 3 times more likely, and the third of the three buttons is kept for the likeliest bat that has not been named here.

| Named recordings per species | First suggestion right, before | now | Bats already named, before | now | Newcomer among the three, before | now |
|---|---|---|---|---|---|---|
| 1 | 50% | **56%** | 60% | **71%** | 55% | 52% |
| 2 | 59% | **62%** | 75% | **81%** | 53% | 50% |
| 3 | 63% | **64%** | 81% | **85%** | 52% | 49% |

On average +3.5 points (2.1 to 5.3 over places) for the first suggestion, -2.7 points for the newcomers. Where Listen shows 70% or more it is right in 76 to 82% of the cases, as before, and it is that sure more often. Test 23 looks at the same recordings as Test 22 a second time. 9 places, 424 recordings, 44 species.

## Test 24: frequency and sound together (30 December 2026, `tools/both_together.py`)

After Test 17 the natural step: multiply Listen's probabilities with a rule for the pitch, learned from the same calls. One recipe, fixed before the run, three situations.

| Situation | Listen | Both together | |
|---|---|---|---|
| Evenings from Jambi, 10 labels per kind | 70% | **73%** | better at all three sites, but the pitch alone gets 73% too |
| New place, 3 named recordings per species | **78%** | 74% | |
| New place, nothing named | **45%** | 42% | |

**Not adopted.** With five kinds and no library the pitch helps. With 47 species from other places it hurts: many species share a pitch, and the same species can call at another pitch in another region. The rule said it must not lose more than 1 point anywhere. Listen stays as it is, and shows the known pitches next to each call for the person who decides.

## Test 25: does a bigger library help at new places? (30 December 2026, rules in [PROTOCOL_BETTER.md](PROTOCOL_BETTER.md); `tools/fetch_more_vietnam.py`, `tools/more_vietnam.py`) No gain seen overall

In October our script had kept only recordings that ChiroVox lists with 384 or 500 kHz. This test goes back for the others from Vietnam. 712 of them have a sure name, 650 of those may be downloaded, and for **421** the recording speed is sure (Vu Dinh Thong 225, Neil M. Furey 157, Dai Fukui 33, Vuong Tan Tu 6). Of the other 229, 10 could not be opened. 219 stayed out, as the rules say: for their recordist and detector the bats with a constant tone were not close enough to their known tone, or there was none to check it with. 416 are used, of 51 species, 30 of them new to the library.

**Question 1: do they help?** The 488 test recordings of Test 18, each place once, the recipe of Listen 0.6.0. (Alone, the old library gets 44.3% here and 45.1% in Test 18, because here one place at a time is kept out, there several together, five times over.)

| | Old library | With the added ones | Difference | 95% over recordings | over places |
|---|---|---|---|---|---|
| Species | 44.3% | 47.5% | +3.3 | 0.0 to +6.8 | -3.0 to +11.5 |
| Genus | 80.9% | 80.9% | 0.0 | -2.0 to +2.3 | -1.9 to +2.5 |
| Right one among three | 75.2% | 76.0% | +0.8 | -2.3 to +3.9 | -6.8 to +11.5 |

**No gain by our rule.** The species score rises by the 3 points that were asked for, but the interval over places includes zero. With only as many recordings of each species as before (the control) the difference is +0.7 points.

**Seen afterwards**, so an observation and not a test: all the added recordings are from Vietnam, and so is the gain.

| Test places in | Recordings | Places | Old library | With the added ones | Difference | 95% over places |
|---|---|---|---|---|---|---|
| Vietnam | 259 | 6 | 51.4% | 61.0% | +9.7 | +0.4 to +17.6 |
| Malaysia | 206 | 6 | 37.9% | 33.5% | -4.4 | -9.9 to -1.4 |
| Indonesia | 23 | 3 | 21.7% | 21.7% | 0.0 | -11.1 to +9.1 |

Most of it comes from one expedition in Hoa Binh Province in 2023: 19 of the 25 additional right answers in Vietnam (its 86 recordings go from 41% to 63%). At three of the other five places nothing changed. We checked the expedition for a leak: 80 of the 86 have an added recording of the same species. For 77 of them the nearest one is more than 40 km away, it is never closer than 9 km, and it is at least four years older. In Malaysia the added recordings hurt: more species to choose from, and none of them recorded there.

**Question 2: what to expect at a new place now.** Every place, old and added, is the new one once: 899 recordings, 44 places. **54% species** (45-64 over places), 87% genus (83-91), 79% right among three (75-84). **This is not a step from 45 to 54%.** The test itself has changed: three quarters of it is now from Vietnam, where the library is big, and the added recordings come from four people with one kind of detector each, so library and test often share both.

| New places in (split afterwards) | Recordings | Places | Species | Right species | Right genus | Right among three |
|---|---|---|---|---|---|---|
| Vietnam | 670 | 35 | 40 | 61% (51-71) | 90% (87-93) | 82% (78-88) |
| Malaysia and Indonesia | 229 | 9 | 22 | 32% (23-38) | 77% (62-86) | 68% (52-73) |

A first run of Question 2 told places apart by their coordinates alone and not, as in Test 18, by name as well. One expedition then counted as four places, and the result was 56%. This was found and corrected before anything was published.

**What follows.** A library seems to help where it comes from. 416 recordings from Vietnam do less for a place in Borneo than three named recordings of each species from the place itself (Test 21). Listen stays as it is. So build your library from the region you work in.

## Test 26: a handful of examples, and then another animal? (30 December 2026, rules in [PROTOCOL_ANIMALS.md](PROTOCOL_ANIMALS.md); `tools/other_animals.py`, `tools/gibbon_names.py`, `tools/animal_checks.py`) Works for all four animals, does not pass as we read our rule

WildWard is for every animal, and so far only bats were tested. This is the first look at others. Somebody has a few example clips of an animal. Can the approach of Listen, a ready sound model with a small classifier on top, find that animal in long recordings it has never heard? The data are two open sets from forests of the region, both CC BY 4.0: Danum Valley in Sabah ([Clink and Ahmad 2024](https://zenodo.org/records/10790619)) and Tangkoko in Sulawesi ([Clink and Tasirin 2026](https://zenodo.org/records/18483496)). The example clips come from other recorders than the test recordings, and from other days, except for three of the ten noise clips from Danum: another recorder made them in the same two hours as the test recording. Without these three the average precision changes by less than 0.01, and as many calls are found.

**Taught with a few examples, on the numbers of Perch 2.0.** Average precision says how well the pieces with the animal stand at the top of the list. 1 is perfect, a guess gets 0.04 to 0.07 here.

| Animal | Marked calls in the test | 1 example | 3 examples | 10 examples | Calls found with 10 | Shown wrongly per hour |
|---|---|---|---|---|---|---|
| Northern grey gibbon (*Hylobates funereus*), female | 23 in 2 hours | 0.82 | 0.84 | **0.86** | 87% | 2.5 |
| Helmeted hornbill (*Rhinoplax vigil*) | 5 in 2 hours | 0.60 | 0.80 | **0.89** | 5 of 5 | 4.0 |
| Rhinoceros hornbill (*Buceros rhinoceros*) | 7 in 2 hours | 0.78 | 0.77 | **0.79** | 5 of 7 | 0.5 |
| Tarsier (*Tarsius spectrumgurskyae*), duets | 31 marks in 6 files, 19 different duets | 0.78 | 0.85 | **0.85** | 84% | 3.0 |

The last two columns stand at the threshold where 90% of the pieces shown are right. It is read from the test itself, so it shows what is possible, not what a user would get. A piece is 5 seconds long, and a call counts as found if one piece of it is shown. Of all pieces with the animal, 66%, 73%, 22% and 71% are shown.

The numbers for 1 and 3 examples are means of 20 draws (a draw is one random choice of the examples), and so are the tarsier's with 10. With one example the worst draw was 0.67, 0.36, 0.61 and 0.21. With all 30 clips the tarsier reaches 0.88.

The six tarsier files are one hour on two mornings, recorded by three recorders about 50 m apart ([preprint of the makers](https://ecoevorxiv.org/repository/view/11705/)). So 12 of the 31 marks repeat a duet that another recorder has too. With one recorder for each morning, the one that has all the duets, the result is the same: 0.87, and 16 of 19 found.

**Against the rivals** (average precision; "taught" is always with ten examples; the plain spectrum is the loudness in 64 frequency bands, without any big model)

| Animal | Perch 2.0, taught | Perch, its own class | BirdNET 3.0, taught | BirdNET, its own class | Plain spectrum, taught |
|---|---|---|---|---|---|
| Northern grey gibbon, female | **0.86** | 0.29 | 0.38 | 0.24 | 0.35 |
| Helmeted hornbill | **0.89** | 0.44 | 0.92 | 0.93 | 0.69 |
| Rhinoceros hornbill | **0.79** | 0.79 | 0.29 | 0.83 | 0.42 |
| Tarsier, duets | **0.85** | 0.87 | 0.85 | has none | 0.50 |

**It does not pass, as we read our rule.** The first half of the rule holds: with ten examples the average precision is at least 0.7 and at least 70% of the calls are found, for all four animals. The second half does not: it had to beat both rivals for three of them. It beats the plain spectrum for all four, but the better ready-made class of the two models only for the gibbon. (Read word for word, the rule compares each model with its own class only. Then it would pass: with Perch for the gibbon and the helmeted hornbill, and with BirdNET for the tarsier, because BirdNET has no class for it. We do not count that. A user can have both models and would take the better class.)

**Seen afterwards: the name matters.** Both models list the gibbon of Sabah under its present name, *Hylobates funereus*, and under that name they hardly find it in this recording (0.29 and 0.24). Under *Hylobates muelleri* Perch reaches 0.70, BirdNET 0.29. That name once covered the gibbon of Sabah too. Today it stands for its neighbour, the southern grey gibbon. And the best class of each model is a gibbon that does not live on Borneo at all: *H. klossii* in Perch (0.71), *H. pileatus* in BirdNET (0.57). So nobody who picks the right name from the list would know which one works. Ten examples (0.86) need no name.

**What follows.** Where a big model knows the animal, try the ready-made classes of both models first, under every name the animal may have, and check them on your own recordings. Where they fail, as for the gibbon here, a few clips can go a long way, and Perch is the better base for that: on the numbers of BirdNET the same teaching fails for the gibbon and the rhinoceros hornbill. What happens with an animal that neither model knows is not tested here, because Perch lists all four. That is Test 29, with a worse result.

**Limits.** Two places, two sets by the same group, few calls (5 and 7 for the hornbills). Examples and test come from the same forests, in Danum from the same kind of recorder too (in Tangkoko the examples are from SwiftOne recorders and the test from ARBIMON ones, about 300 m away at the closest). The Danum set holds only ten clips of each animal, so with ten examples there is just one draw. One mark in the tarsier files has no name. We count it as "no tarsier", although another recorder has a marked duet at the same seconds. Counted as a duet, the average precision is 0.87 instead of 0.85. This shows that the idea is worth following. It does not show how good it is somewhere new.

## Test 27: do the examples work in the next forest? (31 December 2026, rules in [PROTOCOL_ANIMALS.md](PROTOCOL_ANIMALS.md); `tools/next_forest.py`, `tools/animal_checks.py`) One yes, two no

Test 26 had few calls, and its examples and test recordings came from the same forest. A second open set by the same people ([Clink and Ahmad 2024](https://zenodo.org/records/14213067), CC BY 4.0) holds 2,756 short clips from other recorders in Danum Valley (February to April 2018), and 209 clips from Maliau Basin, another forest roughly 100 km away (August 2019). Many clips overlap. The 506 with a gibbon from Danum are 350 separate stretches of sound, because two recorders often caught the same call. The 110 from Maliau are 48. The ten examples of each animal are the ones of Test 26. (604 of the clips from Danum come from the same days as one of the examples. Without them the result is the same.) AUC says how often a clip with the animal gets a higher score than one without (1 is perfect, 0.5 is a guess).

| Female gibbon | Danum, other recorders (506 clips) | 95% over recordings | Maliau, the next forest (110 clips) | 95% over recordings |
|---|---|---|---|---|
| Perch, taught with ten examples from Danum | 0.99 | 0.98 to 1.00 | **0.89** | 0.84 to 0.95 |
| Perch, its own class *Hylobates muelleri* | 0.99 | 0.98 to 1.00 | 0.87 | 0.81 to 0.92 |
| Perch, its own class *Hylobates funereus* | 0.99 | 0.98 to 0.99 | 0.79 | 0.72 to 0.86 |
| Plain spectrum, taught with the same ten | 0.94 | 0.93 to 0.96 | 0.75 | 0.63 to 0.91 |

**1. Test 26 holds with many calls: yes.** But the bar was low, and the plain spectrum passes it too. The difference shows at the cut-off where nine of ten clips shown are right:

| Danum, ten examples | AUC, Perch | AUC, plain spectrum | Clips found, Perch | Clips found, plain spectrum |
|---|---|---|---|---|
| Female gibbon (506 clips) | 0.991 | 0.945 | 95% | 5% |
| Helmeted hornbill (23 clips) | 0.999 | 0.996 | 91% | 61% |
| Rhinoceros hornbill (50 clips) | 1.000 | 0.935 | 96% | 40% |

With one clip of each stretch the gibbon stays at 0.99. Longer clips get more tries, so we checked that too: the length of a clip alone gives 0.39 to 0.58. One example is nearly as good as ten here: 0.98 for the gibbon in Danum and 0.89 in Maliau (means of 20 draws).

**2. The examples work in the next forest: no.** 0.89 is just below the 0.90 we had asked for, and the fall of 0.10 is twice what the rule allows. Without the five clips named below it is 0.91, but the fall of 0.08 is still too big. On the same recordings the ten examples are clearly ahead of the class *H. funereus* (by 0.06 to 0.14). The lead over *H. muelleri* (0.00 to 0.05) and over the plain spectrum (-0.01 to 0.26) is not certain. For comparison: taught with about 500 calls from Danum, the makers' own network reached an AUC of 0.98 on their own cut of the Maliau recordings, and an older BirdNET, taught with the same calls, 0.91 and 0.93 ([Clink and others 2024](https://arxiv.org/abs/2407.09976), Table 4).

**3. The cut-off travels: no.** Set in Danum, where nine of ten clips shown are right, it finds 93% of the gibbon clips in Maliau (at least one in 47 of the 48 stretches), but it also shows 32% of the other clips. In Danum it was 2%. With their own cut-offs from Danum, Perch's own classes show even more of the other clips in Maliau (42% and 43%), and the plain spectrum finds none of the gibbon clips.

**Seen afterwards: three of the wrong ones are in the gibbon folder too, and more may be gibbons.** Three files from Maliau lie in both folders of the data set, as gibbon and as noise, the same byte for byte (M10_20190824_060003_865, M11_20190825_060003_1441 and M11_20190825_064003_1185). Two more noise clips overlap a gibbon clip by half (M11_20190823_060003_2005 and M11_20190825_064003_1125). All five count as shown wrongly here. In all, 23 of the 99 clips without a marked gibbon lie within two minutes of a marked one, and 19 of these are shown. Farther away it is 13 of 76, which is still 17%. A duet in Danum lasts 15 minutes on average, and most false finds of the makers' own detector there were phrases of male solos ([Clink and others 2023](https://www.frontiersin.org/articles/10.3389/fevo.2023.1071640/full)). The set has no folder for the male's song, so if it is there, it is among the noise. We have not listened to the clips.

**A brake on Test 26.** There Perch hardly found the gibbon under its present name. In these clips from Danum the present name does as well as *H. muelleri*, but in Maliau it falls behind again (0.79 against 0.87). So the trap comes and goes. Trying several names is cheap.

## Test 28: a few answers from the new forest (31 December 2026, rules in [PROTOCOL_ANIMALS.md](PROTOCOL_ANIMALS.md); `tools/next_forest.py answers`, `tools/animal_checks.py`) No help seen

With bats, three named recordings of each species from the new place were the cure (Test 21). Here a user answers a few clips from one recording in Maliau, half of them with a gibbon. The test clips are those of the other Maliau recordings. 50 draws. Each cell shows the value without the answers, then with them.

| Answers of each kind | AUC | Gibbon clips found | Other clips shown |
|---|---|---|---|
| 1 | 0.895, then 0.896 | 94%, then 92% | 32%, then 32% |
| 3 | 0.890, then 0.893 | 93%, then 89% | 32%, then 27% |
| 5 | 0.890, then 0.886 | 93%, then 88% | 32%, then 27% |

**No help by our rule**, which asked for a rise of 0.03 in the AUC and half as many wrong clips. The two tests ask different things: with the bats it is which of many species, here it is gibbon or not. And if many of the wrong clips do hold gibbons, no answer can cure that. Without the three double files it is still no help: with three answers the AUC goes from 0.907 to 0.915 and the other clips from 30% to 26%.

**What follows from both.** Ten examples from one forest still put the best clips of the next one first: in Maliau 47 of the first 50 are right (they come from 28 different stretches). Perch's class *H. muelleri* gets 44 without any example, and a guess would get 26, because more than half of these clips hold a gibbon. A whole recording from another forest, where gibbons are much rarer, is not tested yet. How far down the list to trust it has to be checked by ear in every forest anew. **Limits:** one animal, and in Maliau seven recordings from two recorders in four days. The two parts of the set are also made differently: in Danum a detector cut out sounds of different length, in Maliau the clips are fixed windows, so not all of the fall has to come from the forest. And 49 of the 2,756 clips from Danum carry only the name of the make and not the number of the recorder (without them the AUC is the same).

**Corrected twice in the night to 31 December 2026.** The first version of Tests 26 to 28 called overlapping clips "calls", counted the tarsier duets once for every recorder, said that all example clips come from other days and the same kind of recorder, and did not know about the double files. The second one still advised a few clips for animals that no big model knows, which Test 26 had not shown, did not say how our rule of Test 26 can be read, and had two numbers rounded wrongly (0.67 and 0.75). The rules file keeps its old wording, with notes after the run under Tests 26, 27 and 29. No yes or no changed.

## Test 29: frogs that are in neither list (31 December 2026, rules in [PROTOCOL_ANIMALS.md](PROTOCOL_ANIMALS.md); `tools/frogs.py`) No for the three, yes for frogs in general

The big models Perch 2.0 and BirdNET 3.0 together know fewer than one in five frogs of Southeast Asia. (Our own count: about 900 frogs and toads have three or more records in the open database GBIF from the eleven countries between Myanmar and Timor-Leste, and 18% of them are in one of the two lists.) Can a few examples teach a frog that is in neither list? We found no marked recordings of such frogs from the region, so this test is from Brazil: AnuraSet ([Cañas and others 2023](https://zenodo.org/records/8342596)), 1,612 open recordings of one minute from four places, with the start and end of every stretch of calls marked by a herpetologist. 29 frogs call often enough for a test. The names of 26 are in Perch's list, the names of three are in neither. Ten pieces of 5 seconds with the frog and 50 without it teach the small classifier. The test is the other nights at the same place. 20 draws.

A frog passes if at least half of its pieces are found at the cut-off where 8 of 10 shown are right, and if the AUC inside its minutes is at least 0.75. That AUC compares pieces with and without the frog from the same minute, so a program cannot pass by knowing the evening. The cut-off is read from the test itself, so these numbers show what is possible and not what a user would get.

| Frog in neither list | Minutes and nights with it | Share of the pieces with it | Average precision, 10 examples | Pieces found where 8 of 10 shown are right (lowest and highest draw) | AUC inside its minutes | Average precision, plain spectrum | Average precision, Perch's best class of a relative |
|---|---|---|---|---|---|---|---|
| *Boana leptolineata* | 47, 21 | 5% | 0.29 | **6%** (0 to 48) | 0.76 | 0.18 | 0.17 |
| *Elachistocleis matogrosso* | 31, 10 | 4% | 0.32 | **13%** (0 to 49) | 0.80 | 0.15 | 0.65 |
| *Physalaemus marmoratus* | 19, 5 | 2% | 0.51 | **40%** (0 to 85) | 0.97 | 0.03 | 0.74 |

1. **It works for the frogs in neither list: no.** None of the three reaches half of its pieces. *Physalaemus marmoratus* called on five nights only, and 7 of its 20 draws reach half. For the other two none does. For two of the three, Perch's ready-made class of a relative is better than the ten examples. That class was picked with the test itself, which is generous. Picked by the ten examples it is still better for *Elachistocleis matogrosso* (0.56), but not for *Physalaemus marmoratus* (0.48).
2. **It works for frogs in general: yes,** for 17 of 29, and 15 were needed. (20 reach half of their pieces, three of them fall at the second condition.) With one, three and five examples it is 5, 13 and 16 frogs, with the plain spectrum and ten examples 6. But all 17 are frogs that Perch knows anyway, and on average its ready-made classes do as well without any example: 19 of the 26 pass the same bar. Not frog by frog: for five of the 26 the ready-made class finds less than 10% of the pieces. For two of these five the ten examples do find the frog (*Pithecopus azureus* 80%, *Phyllomedusa distincta* 66%).

**Seen afterwards: one of the three is not unknown.** *Elachistocleis matogrosso* is today counted as the same species as *E. bicolor* ([Novaes-e-Fagundes and others](https://doi.org/10.1093/zoolinnean/zlac057)), and that name is in both lists. Perch's class *E. bicolor* finds 37% of its pieces without any example, the ten examples 13%. It is the trap of the gibbon's name again (Test 26), and this time we fell into it ourselves. So only two of the three are really unknown, and neither passes.

**It learns mostly the frog, not the evening.** Frogs call when season and weather are right, so a program could cheat. As a check we took the ten examples from the same minutes, but from the seconds in which the frog does not call. Then the program finds 7% of the pieces instead of 63% (means over the 29 frogs), and inside the minutes it is close to guessing (AUC 0.56 instead of 0.85). Something of the evening may remain: *Boana faber*, *Leptodactylus latrans* and *Sphaenorhynchus surdus* are found often enough and fail only because the AUC inside their minutes is below 0.75 (0.748, 0.673 and 0.747).

**Rare frogs fail more often, but that is not the whole reason.** The three are in 2 to 5% of the pieces, the average frog here is in 20%, and eight right ones among ten are harder to reach for a rare animal. So we worked out from the same scores what would be found if every frog were in 20% of the pieces. Then 22 of the 26 known frogs reach half. Of the three only *Physalaemus marmoratus* does (63%), *Boana leptolineata* stays at 22% and *Elachistocleis matogrosso* at 27%. But three frogs that Perch knows end even lower: *Dendropsophus cruzi* (13%), *E. bicolor* (9%) and *Sphaenorhynchus surdus* (9%). So this test cannot say that being unknown is the reason. *Physalaemus marmoratus* has a trouble of its own: 69 of its 85 pieces hold only faint calls.

**A relative can help.** We let the ten examples pick the class of Perch that fits them best among the frog's relatives (same genus, never the frog's own name in the data set) and put its ranking together with the taught one. Over the 29 frogs this finds 67.5% of the pieces instead of 62.5% (95% over frogs: 2 to 8 points more), and 20 frogs pass instead of 17 (five more, two fewer). For *Elachistocleis matogrosso* it is 36% instead of 13%, for *Physalaemus marmoratus* 52% instead of 40%, but for *Boana leptolineata*, where no relative fits, 1% instead of 6%. This was not in the rules, so it needs its own test on other recordings. One other change, half of the counter-examples from the frog's own minutes, did nothing on average (62.4%). The three frogs in neither list gained a little (10%, 22% and 48%), but none reaches half.

**Corrected on the way.** The script first took the date in the file name as the night, which cuts every night in two at midnight. With real nights, from noon to noon, the AUC inside the minutes of four frogs moved across the line of 0.75. That changed three verdicts, and 18 frogs became 17. That is also why the table has 21, 10 and 5 nights where the rules have 19, 8 and 4.

**What follows.** Where a big model knows the frog, try its ready-made class first, check it by ear, and try its other names and those of its relatives too. Where none knows it, ten examples are not enough for a rare frog. **Limits:** Brazil and not Asia, examples and test from the same microphone and often from nights close together, only two frogs that are really unknown, more than half of the marks are faint calls, BirdNET was only looked up here and not run, and 4 of the 29 verdicts stand right at the line (three with an AUC between 0.747 and 0.753 where 0.75 was asked, one with 49% of the pieces found where 50% was asked).

## Test 30: a user who answers yes or no (31 December 2026, rules in [PROTOCOL_ANIMALS.md](PROTOCOL_ANIMALS.md); `tools/frogs.py answers`, `reasons`) Two no

Nobody would stop at ten examples. A program can ask, and the user says yes or no. The idea is not ours. It is called active learning, and others have used it with Perch ([Dumoulin and others 2025](https://arxiv.org/abs/2505.03071)). Here a user starts with one example of the frog. Then the program shows ten pieces per round, the five it likes best and the five it is least sure about, and learns anew after every round. It also learns from 50 random pieces of the same nights that count as "no" without being asked about. Some of these do hold the frog, which a real program could not know either. Frogs, places, nights and the cut-off read from the test are those of Test 29, and the answers come from the marks of the makers. For comparison, another user answers as many pieces picked at random.

| Pieces found where 8 of 10 shown are right | All 29 frogs | The ten rarest | The other 19 | *B. leptolineata* | *E. matogrosso* | *P. marmoratus* | Frogs that pass |
|---|---|---|---|---|---|---|---|
| Ten examples, 50 sure counter-examples (Test 29) | 63% | 31% | 79% | 6% | 13% | 40% | 17 |
| 50 answers, picked by the program | 51% | 35% | 59% | 7% | 27% | 41% | 11 |
| 50 answers, picked at random | 48% | 17% | 65% | 2% | 8% | 21% | 12 |
| 100 answers, picked by the program | 60% | 42% | 69% | 15% | 41% | 53% | 15 |
| 100 answers, picked at random | 56% | 24% | 74% | 5% | 11% | 25% | 14 |

A frog passes as in Test 29: at least half of its pieces found, and an AUC inside its minutes of at least 0.75. With the one example alone the program finds 17%. After 10 and 20 answers it finds 27% and 36%, with random pieces 27% and 35%. Average precision and the AUC inside the minutes are in `results/frogs_answers.json`.

1. **It works for the frogs in neither list with 50 answers: no.** Two of the three had to pass, and none does. With 100 answers one does, *Physalaemus marmoratus*, but only just (53%), so it is a no as well.
2. **Asking about the right pieces helps: no,** not over all frogs. After 50 answers the program finds 2 points more than random pieces do (95% over frogs: -3 to +8). We had asked for 10.

**Seen afterwards: where the frog is rare, it does help.** For the ten rarest frogs the program's questions double what is found after 50 answers, 35% instead of 17% (+11 to +24 points, better for 9 of 10). With random pieces the user hears such a frog 2 times in 50 answers, with the program's 32 times. Of all 16 frogs that are in up to 12% of the pieces the program is better for 14, of the 13 more common ones for none.

**Where it is common, two things come together.** For the other 19 the program's questions are worse than random pieces (59% instead of 65%). Of the 50 pieces that count as "no" without being asked about, 14 hold the frog there (for the ten rarest it is 2). And 44 of the 50 answers are a yes, so there are only 6 real "no" to set against them. With random pieces it is 36. The wrong pieces cost both ways a lot: without them both find about 80%. Over all 29 frogs the program is then 6.8 points ahead (3.7 to 10.5), which is still less than the 10 we had asked for.

**Ten examples first, then questions.** After ten examples and 50 answers the program finds 59% over all frogs and 39% for the ten rarest, against 51% and 35% from one example. For the ten rarest that is also more than with the ten examples and their 50 sure counter-examples alone (31%). Over all frogs it is less (63%), again because of the unasked pieces.

**The way of picking matters for the common frogs only.** Over all frogs the ten pieces closest to the line between yes and no find 56% after 50 answers, our mix 51%, the ten best ones 41%. For the ten rarest it makes little difference (36%, 35% and 32%).

**What follows.** Where an animal is rare, the program's questions are worth the time, best after a few ready examples. Where it is common, random pieces do as well or better. And pieces that nobody has checked should not count as "no" where the animal is common. All of this comes from looking at the results, so it needs its own test on other recordings. A hundred answers are eight minutes of pure listening. **Limits:** the same recordings as in Test 29, so this is no independent proof, and a user who is never wrong. The cut-off is read from the test: at its own line between yes and no the program finds 34% after 50 answers and not 51% (84% of what it shows there is right). Brazil and not Asia.

## Test 31: clearing what is no bat in pages (1 January 2027, rules in [PROTOCOL_PAGES.md](PROTOCOL_PAGES.md); `tools/junk_pages.py`) No

After 25 answers Listen lays out the 40 passes it takes least for a bat. The user marks the bats among them and clears the rest with one button, Listen learns, the next page comes. A page with more than 4 bats ends it. The 6,000 passes of Test 20, each site on its own, 20 runs each. The rules were written before the run and saved in this repository in the same commit as the result, so no commit date shows the order.

| Site | Passes without a bat mark that were cleared | Worst and best run | Of all marked bats, the share that lay on cleared pages | Cleared by the plain rule "nothing measurable first" | Cleared with the measurements alone, without Perch |
|---|---|---|---|---|---|
| BP1 | **20%** | 0 to 46% | 1.1% | 5% | 18% |
| BP2 | **21%** | 0 to 50% | 1.1% | 6% | 9% |
| BP3 | **37%** | 0 to 62% | 1.3% | 0.4% | 9% |
| *Needed at every site* | *60%* | | *at most 5%* | *10 points less than Listen* | |

**It is not built.** Two of the three conditions hold, the main one does not. Some runs end on the first page.

The rules call the rival "no clear call first". The script put only those passes first in which no call could be measured at all, 7 to 9% of what is no bat. With everything Listen calls unclear (Test 17) the first page nearly always ends it: 0, 2 and 0% cleared. The verdict is the same.

**Seen afterwards** (`tools/junk_pages_look.py`). The first dozen pages hold about 2 to 3 bats in 40 on average (BP1 and BP2; 1 to 2 at BP3), so chance alone often puts five on one of them, and our rule then ends the run. Another stopping rule would clear more. We did not try one, because on the same recordings it would be a rule made to fit. The simulated user who overlooks every second bat "cleared" more (46 to 58%), because he marks fewer bats on a page and so stops later.

**The groups Listen has today** hold 29 to 43% of what is no bat in groups of ten or more with at most one bat in ten. That is for a user who knows which groups these are.

### What it costs to trust "not a bat" unseen

Listen's table `activity.csv` leaves out passes that only Listen takes for "not a bat". Among the passes nobody had answered, that hits this share (mean of the three sites):

| Random answers given | Passes under a bat mark, taken for "not a bat" | The others, taken for "not a bat" |
|---|---|---|
| 25 | 18% | 78% |
| 50 | 16% | 80% |
| 100 | 15% | 84% |
| 200 | 14% | 85% |

**How many of these are really bats?** Looked at afterwards, because more answers hardly help, and that is odd.
- *On pictures* (`tools/junk_pages_pictures.py`, `results/junk_pages_seen.json`): 40 of the marked passes Listen loses even after 1,000 answers, mixed with 80 others and judged without knowing which is which. 14 of the 40 show a row of bat calls, 10 only insects or noise, 10 one or a few flat tones, 6 are unclear. Of 40 marked passes that Listen keeps, 35 show a row of bat calls. The looking was done by an AI, not by a bat expert.
- *By pitch* (`tools/junk_pages_pitch.py`): when the pass also has to lie at the pitch of the expert's box, 12% are lost after 100 answers, and 9% when its calls are clear as well. Of the marked passes at another pitch it is 64%. An expert's box covers everything that sounds during that time, insects too.

So the share of real bats that is lost after 100 answers is roughly one in ten, and somewhere between 5 and 15 in 100 by the way of counting. Since version 0.7.0 Listen writes into that table how many passes were left out unchecked.

**Limits.** Three sites in one oil palm plantation, recordings used before in Tests 17, 20 and 24, half bats and half not by our choice, and a simulated user who answers like the expert marks and says only "bat" or "not a bat", while the app's user names species. About 14 in 100 passes without a mark are probably bats (Test 17). The calls were measured with Listen as it was before the echo repair of 30 December, and an answer counts once here and three times in Listen. A reviewer, an AI agent of the project, put both right and got 26, 19 and 41% cleared and the same table within half a point.

## Tests 32 to 34: finding the bats in the pile "not a bat" (1 January 2027, rules in [PROTOCOL_BAT_OR_NOT.md](PROTOCOL_BAT_OR_NOT.md); `tools/second_look.py`, `tools/bat_or_not_more.py`, `tools/split_vote.py`) Three no

Test 31 showed that Listen takes some bats for "not a bat". Four cheap ways to get them back, in three tests, on the same passes of the same evenings. None of them goes into Listen.

**Test 32, A: a second look at the pile, the most bat-like first.** After 100 answers the first quarter of the pile, about 240 passes, holds 53%, 55% and 59.5% of the bats in it (by chance 25%). 60% was needed at every site. No. The first tenth holds 26 to 32% of them, the first half 75 to 83%.

**Test 32, B: ask about the passes Listen is least sure of,** instead of random ones. After 100 answers 3.0, 3.7 and 4.6 points fewer bats are lost, and about as many of the others are taken for bats. 4 points were needed at every site. No, but close, and better at all three. After 200 answers it is 1.6, 3.8 and 3.2 points. The other numbers the rules ask for are in `results/second_look.json`. It fits what Test 30 saw for rare frogs, so it deserves a test on fresh recordings.

**Test 33: use what Listen measures and ignores** (how many calls, how loud, in what rhythm, and what else is heard within a minute). Developed on one site, confirmed once on the other two. What else is heard brought nothing on the first site, so only the rest went on. The error falls by 0.2 and 0.3 points, 2 were needed. No. Worth keeping from it: when a bat has to lie at the pitch of the expert's box, Listen as it is ranks a bat above something else in 93.4% and 93.5% of the cases at these two sites after 100 answers from the same site. Test 17 gave 90%, with answers from the other sites and matched by time only.

**Test 34: "not a bat" must beat all bats together.** It is one answer against a whole library, so unsure about the kind, the bats might share the votes. With the app's own code, old and new rule on the same answers:

| Situation | Bats lost, old rule | new | Others kept, old rule | new | Error, points less |
|---|---|---|---|---|---|
| library, 25 random | 17% | 14% | 15% | 18% | 0.1 |
| library, 100 random | 11% | 10% | 15% | 17% | 0.0 |
| library, 30 no bat, 10 bats | 31% | 28% | 8% | 9% | 1.1 |
| library, 75 no bat, 25 bats | 22% | 19% | 9% | 10% | 0.9 |
| no library, 25 random | 18% | 16% | 14% | 16% | 0.6 |
| no library, 100 random | 12% | 11% | 15% | 16% | 0.1 |
| no library, 30 no bat, 10 bats | 33% | 31% | 8% | 8% | 0.6 |
| no library, 75 no bat, 25 bats | 23% | 22% | 8% | 9% | 0.5 |

Half a point on average with the library, 3 were needed. No. The first run of this test gave exactly 0.0 everywhere, because it had loaded the program without the change; the script now puts the rule in itself.

**What these tests do say.** How many bats are lost depends on the answers and not on the recipe. With 30 passes marked "not a bat" and only 10 bats named, three in ten bats are lost, with 100 mixed answers about one in nine. At the very start it is worse: after 10 times "not a bat" and only three named bats about half of the bats are lost (46 to 54%), with ten of each 17 to 19% (seen afterwards, `tools/early_answers.py`, 12 runs for each site). Between 200 and 1,000 answers it hardly changes any more (`tools/second_look_why.py`), partly because some of these marked passes show no bat (Test 31). So the advice to a user is: name bats early, at least as many as you mark as noise, and look through what is left out. **Limits** as in Test 31: the same recordings for the fourth time or more, three sites in one plantation, a simulated user.

## Test 35: counting the bat passes of a night from passes drawn at random (1 January 2027, rules in [PROTOCOL_COUNT.md](PROTOCOL_COUNT.md); `tools/count_night.py`) Yes

Nobody answers 4,000 passes of one night. But if the passes to answer are drawn at random, the share of bats among the answers is a fair guess for the whole night, with a range that can be worked out, whatever the program thinks of the passes. The user answers 100, then ten at a time, until the range is within plus and minus 20%.

Eight evenings at two sites in Sumatra (Darras et al. 2021, CC BY, see Test 17), one to four hours each and none after 22:04, 200 runs each. The truth is the experts' marks. The user is a script that draws from the same marks: no person has counted a night with it in this test, and the hours after 22:04 were never looked at.

| Site and night | Passes | Under a bat mark | Answers needed, plus and minus 20% (median) | Truth inside the range | Error in 9 of 10 runs at most | Answers for 10% | Truth inside when one answer in twenty is wrong |
|---|---|---|---|---|---|---|---|
| BP2 2019-05-24 | 1,086 | 66% | 100 | 95% | 11% | 170 | 94% |
| BP2 2019-05-30 | 3,269 | 62% | 100 | 98% | 12% | 220 | 94% |
| BP2 2019-05-31 | 1,011 | 60% | 100 | 94% | 14% | 210 | 92% |
| BP2 2019-05-26 | 3,221 | 43% | 130 | 94% | 15% | 450 | 94% |
| BP2 2019-05-23 | 4,597 | 36% | 170 | 94% | 17% | 610 | 94% |
| BP3 2019-05-21 | 3,685 | 25% | 270 | 96% | 16% | 885 | 82% |
| BP3 2019-05-24 | 3,755 | 17% | 420 | 94% | 17% | 1250 | 57% |
| BP3 2019-05-31 | 4,663 | 12% | 600 | 92% | 19% | 1720 | 24% |

**It passes both rules.** The truth is inside in at least 91.5% of the runs at every night (90% was needed), and the middle night takes 150 answers (350 were allowed; the two in the middle take 130 and 170). The night with the smallest share of bats takes 600. These are middle values: on that night 690 answers are enough in 9 of 10 runs. For plus and minus 30% it takes 100 to 290. The other numbers the rules ask for are in `results/count_night.json`.

**Where it breaks: wrong answers when only few of the passes are bats.** When one answer in twenty is wrong, the truth is inside in only 24% of the runs at the last night of the table. It has the most passes of all eight, but only 12% of them are bats. So most mistakes turn noise into bats, and the count comes out too high. No number of answers repairs that. Where a third of the passes or more are bats it hardly matters.

**Seen afterwards: a whole site costs no more than a night** (`tools/count_site.py`). How many answers it takes depends on the share of bats and hardly on the number of passes. So all nights of a site can be counted together. Here those with 1,000 passes or more, as above:

| Site | Nights | Passes | Under a bat mark | Answers for 20% (median) | Truth inside the range | Answers for 10% |
|---|---|---|---|---|---|---|
| BP1 | 5 | 15,018 | 38% | 160 | 96.5% | 600 |
| BP2 | 5 | 13,184 | 48% | 110 | 94.5% | 400 |
| BP3 | 3 | 12,103 | 18% | 435 | 95.0% | 1,570 |

With one fixed random order for the whole site, the answers are at the same time the first ones of every single night, so nothing is answered twice. BP1 is the site the idea was tried on before the rules were written.

**What it is not.** It counts passes, not animals: one bat can pass fifty times. Nights differ by far more than 20%, so one counted night says little about a place. A rare kind is not counted well, and not finding it does not mean that it is not there. The eight nights come from one plantation. The idea is not ours. Navine and others (2024, [doi 10.3389/fbirs.2024.1380636](https://doi.org/10.3389/fbirs.2024.1380636)) estimate from checked clips how often a bird calls, whatever the program's score. They draw the clips from groups sorted by that score, which can save answers. We draw from all passes alike, a plain random sample. People who count bats work with validated samples too.

**As it is built into Listen 0.7.0** it does a little more than the test. What was seen fewer than five times gets a range that starts lower, because a rare kind is only in the table at all when it happened to be drawn. What somebody has looked at outside the draw is certain and bounds the range. A recording that lies in the folder twice gets two places in the draw. A label for a whole group is no answer, because nobody looked at each pass. With Listen's own code, looked at after every single answer and stopped at the first "good enough", the truth is inside in 94.8 to 96.1% of 2,500 runs for each of the eight evenings (`tools/count_promise.py`, no wrong answers).

**Put right before it was published.** AI reviewers of the project found most of these points, and that the rules say the nights hold 12 to 59% bats. By the definition of the test it is 12 to 66%.

## The finished program: WildWard Listen 0.6.0 (30 December 2026, `tools/measure_library.py`, `tools/final_listen.py`)

Nothing is chosen here. These are the recipes of Tests 18, 21 and 23 once more, with the measurements and the rule for named bats that go out with version 0.6.0. The sound is cut by our test scripts here, the five loudest windows of a recording and one answer per recording. With the app's own pass finder (up to two clear passes from each of 566 of these recordings) it comes out the same: 81% at places it knows, 47% at a new place with nothing named, 84% after three named recordings. Library recordings, 95% intervals over places.

| Situation | Right at the first try | Right one among the three it offers | Right genus | Right where 70% or more is shown |
|---|---|---|---|---|
| Places it knows (590 recordings, 47 species) | 82% (75-87) | 96% (92-97) | 92% | 94% (of 64% of the recordings) |
| **New place, nothing named**, species the library holds (488, 38 species) | 45% (39-54) | 75% (69-81) | 81% | 69% (of 32% of the recordings) |
| New place, nothing named, all species there (435, 44 species) | 31% (23-49) | 57% (41-77) | 77% | 51% (of 25% of the recordings) |
| New place, 1 recording of each species named | 69% (64-78) | 88% (84-93) | 88% | 89% (of 48% of the recordings) |
| New place, 2 named | 78% (73-86) | 91% (88-95) | 90% | 92% (of 61% of the recordings) |
| **New place, 3 named** | 82% (78-90) | 94% (91-97) | 92% | 94% (of 67% of the recordings) |
| New place, 3 named, tested on another day (292) | 75% (68-85) | 91% (88-97) | 90% | 88% (of 54% of the recordings) |
| A third of the species not named yet, 3 named of the others: the named ones | 84% (80-90) | 95% (92-98) | 92% | 94% (of 70% of the recordings) |
| the same, the newcomers | 18% (12-36) | 50% (36-68) | 74% | 23% (of 35% of the recordings) |

Read the last row twice. A bat nobody has named here is offered as one of three in half of the cases only, and where Listen is sure of itself it is mostly wrong about it. So: listen to every pass before confirming, and use "Not in my library".
