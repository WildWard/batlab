# Test 26: a handful of examples, and then another animal? Rules, written before the run

30 December 2026. WildWard is for every animal, and so far only bats were tested. This is the first look at others, on two open sets from forests of the region. The data were downloaded and the number, length and place of the marks were looked at before these rules were written. No score was computed.

**Question:** if somebody has a few example clips of an animal, can the approach of Listen (a ready sound model and a small classifier on top) find that animal in long recordings it has never heard?

**Data, both CC BY 4.0**
- Danum Valley, Sabah ([Clink and Ahmad 2024](https://zenodo.org/records/10790619)): 10 clips each of female gibbon (*Hylobates funereus*), helmeted hornbill, rhinoceros hornbill and noise. Test: one recording of two hours, marked by hand, with 23, 5 and 7 calls.
- Tangkoko, Sulawesi ([Clink and Tasirin 2026](https://zenodo.org/records/18483496)): 30 clips with tarsier duets and 217 of noise. Test: six recordings of one hour, 31 duets. The makers' own detector was trained on the same clips.

**The recipe, fixed, nothing is tuned:** a sound model turns every window (one each second) into numbers. Perch 2.0 (5 seconds) and BirdNET 3.0 (3 seconds) are both tried. On top the classifier of Listen (all columns scaled, logistic regression, C = 0.05, both classes weighted alike). Every example clip counts the same, whatever its length.

**How many examples:** 1, 3, 5 and 10 clips of the animal (tarsier also 30), 20 random draws. Counter-examples: all noise clips, and for Danum as many clips of each of the two other animals.

**Rivals**
1. The model's own ready-made class for the animal, where it has one, without any teaching.
2. The same classifier on a plain spectrum: 64 frequency bands per window instead of the sound model.

**Score.** The test recordings are cut into pieces of 5 seconds. A piece has the animal in it if a mark covers at least one second of it; pieces that are only touched are left out. The score of a piece is its best window.
- Average precision (1 is perfect, chance is the share of pieces with the animal).
- Then the threshold at which 90% of the pieces shown are right is looked up, and at this threshold: the share of the marked calls of which at least one piece is found, and the pieces shown wrongly per hour. This threshold is read from the test itself, so it shows what is possible, not what a user would get.

**It counts as working for an animal** if with 10 examples the average precision is at least 0.7 and at least 70% of the marked calls are found at that threshold, with one of the two sound models. **The approach passes** if it works for at least three of the four animals and beats both rivals for at least three of them.

**Known weaknesses, said now:** two places, two sets by the same group, few calls (5 and 7 for the hornbills), and the test recordings come from the same forests and the same kind of recorder as the examples. So this can show that the idea is worth following. It cannot show how good it is somewhere new.

# Test 27: do the examples work in the next forest? Rules, written before the run

31 December 2026, 01:57. Test 26 had two weak spots: few calls, and examples and test from the same forest. A second open set by the same people ([Clink and Ahmad 2024, "A labelled dataset of the loud calls of four vertebrates"](https://zenodo.org/records/14213067), CC BY 4.0) holds short clips from other recorders in Danum Valley and from **Maliau Basin**, another forest roughly 100 km away, recorded in August 2019, a year after Danum. Only the names and numbers of the clips were looked at before these rules were written. No score was computed.

**Data**
- Examples: the same clips as in Test 26 (ten each of female gibbon, helmeted hornbill, rhinoceros hornbill and noise, Danum, recorders S10 to S14). Nothing new is chosen.
- Same forest: 2,756 clips from ten other recorders in Danum (SW1 to SW10): 506 gibbon, 23 helmeted hornbill, 50 rhinoceros hornbill, 6 argus, 2,171 noise.
- Next forest: 209 clips from Maliau: 110 gibbon, 4 rhinoceros hornbill, 95 noise. Only the gibbon has enough clips there.

**The recipe** is that of Test 26, unchanged: Perch 2.0, one window each second, logistic regression with C = 0.05, all noise examples and those of the other two animals as counter-examples. 1, 3, 5 and 10 examples, 20 random draws (one for ten). The score of a clip is its best window.

**Score:** the area under the ROC curve (AUC: how often a clip with the animal gets a higher score than one without; 0.5 is chance), because it does not depend on how many clips of each kind there are. 95% intervals by drawing whole recordings, 2,000 times, because calls from one recording belong together. And what a user would meet: the cut-off is set in Danum, where nine of ten clips shown are right, and kept in Maliau. How many calls does it find there, and how many of the other clips does it show wrongly?

**Rivals:** Perch's own classes for the gibbon under both names (*Hylobates funereus* and *H. muelleri*), and the plain spectrum of Test 26.

**What counts**
1. *Test 26 holds with many calls* if with ten examples the AUC in Danum is at least 0.90 for all three animals.
2. *The examples work in the next forest* if with ten examples the AUC for the gibbon in Maliau is at least 0.90 and at most 0.05 below the one in Danum.
3. *The cut-off travels* if the one set in Danum finds at least 70% of the gibbon calls in Maliau and wrongly shows at most 10% of the other clips.

**Known weaknesses, said now:** one animal in one other forest, clips cut out by people instead of whole recordings, and the same team and make of recorder in both forests.
