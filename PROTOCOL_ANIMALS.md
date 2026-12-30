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
