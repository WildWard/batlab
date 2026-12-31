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

*Note after the run, 31 December 2026:* the rules above stay as they were. Learned since: three of the ten noise examples from Danum come from the two hours of the test recording, the 31 tarsier marks are 19 different duets (three recorders at once), and in Tangkoko examples and test come from different makes of recorder.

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

*Note after the run:* Maliau was recorded about a year and a half after Danum, not one year. Three files lie in both folders of the Maliau set, as gibbon and as noise.

# Test 28: a few answers from the new forest. Rules, written before the run

31 December 2026, 02:09, after the result of Test 27 was known: in Maliau the ten examples from Danum rank the clips well, but the cut-off set in Danum shows far too many wrong ones. With bats, three named recordings of each species from the new place were the cure (Test 21). Is it so for the gibbon?

**Data and recipe** as in Test 27. In addition the user has answered k clips with a gibbon and k clips without one, all from a single recording in Maliau (one recorder, one morning). k is 1, 3 and 5. These answers count three times as much as the examples from Danum, as in Listen. The test clips are those of the other Maliau recordings. 50 draws: a recording that has at least five clips of both kinds, then k of each kind from it. The same draws and test clips are also scored without the answers.

**Score:** AUC in the other Maliau recordings. And the cut-off, set in Danum as before (nine of ten clips shown there are right, with the model that has learned the answers): how many calls does it find in the other Maliau recordings, how many of the other clips does it show wrongly?

**It counts as a cure** if with three answers of each kind the cut-off finds at least 70% of the calls and wrongly shows at most 10% of the other clips. **It counts as a help** if the AUC rises by at least 0.03 and the wrongly shown clips fall by at least half. Anything else is "no help seen".

**Known weaknesses:** seven recordings from two recorders in four days, so the "other" recordings are close to the answered one. It shows what answers from the same place do, not what they do for a third forest.

# Test 29: frogs that no big model knows. Rules, written before the run

31 December 2026, 02:23. Perch 2.0 and BirdNET 3.0 together know only about one in five frogs of Southeast Asia. So for frogs one question matters: can a few examples teach a frog that is in neither list? We found no marked recordings with such frogs from the region. The nearest thing is AnuraSet from Brazil ([Cañas and others 2023](https://zenodo.org/records/8342596), CC BY 4.0): 1,612 recordings of one minute from four places, with the start and end of the calls marked by experts. Before these rules only the marks were counted (which frog, how many minutes, how many nights) and the names looked up in both lists. No recording was run through anything.

**The frogs:** every frog that calls in at least 15 minutes on at least four nights at one place, there where it calls most. That makes 29. Three of them are in neither list, also not under an older name we know of: *Boana leptolineata* (47 minutes, 19 nights), *Elachistocleis matogrosso* (31, 8) and *Physalaemus marmoratus* (19, 4). The other 26 are in Perch's list and are the comparison. A fourth unknown one, *Rhinella scitula*, calls in one minute only.

**Pieces:** every minute is cut into twelve pieces of 5 seconds. A piece has the frog if marks cover at least 0.3 seconds of it, because many calls are shorter than a second. Pieces that are touched less are left out.

**The recipe** is that of Test 26: Perch 2.0 and logistic regression with C = 0.05. The nights of the place are split into two halves at random, those with the frog and those without it separately. From the first half come ten pieces with the frog, from ten different minutes where there are as many, and 50 pieces without it. The test is every piece of the other nights at that place. 20 draws. The same with 1, 3 and 5 examples, always with 50 pieces without the frog.

**Rivals:** 1. Perch's own class for the frog. For the three unknown ones, the best of all its classes of the same genus, chosen with the test pieces, which is generous. 2. The plain spectrum of Test 26, taught with the same pieces.

**Score:** average precision. And at the cut-off where eight of ten pieces shown are right (read from the test itself): the share of the pieces with the frog that are found. **A trap:** frogs call when season and weather are right, so a program could learn the evening and not the frog. Therefore a second score looks only inside the minutes in which the frog calls: the AUC of the pieces with it against the pieces without it, both ranked within their own minute.

**It works for a frog** if with ten examples, averaged over the draws, at least half of its pieces are found at that cut-off and the AUC inside the minutes is at least 0.75 (where there are at least 30 pieces of both kinds). **It works for unknown frogs** if it works for at least two of the three, and their average precision is above both rivals. **It works for frogs in general** if it works for at least 15 of the 29.

**Known weaknesses, said now:** Brazil and not Asia, examples and test from the same microphone, few nights for *Physalaemus marmoratus*, and more than half of the marks are faint calls (8,870 of 16,068 are marked as low quality by the makers).

*Note after the run:* the night counts above took the date in the file name as the night. From noon to noon it is 21, 10 and 5 nights, and the 29 frogs stay the same. *Elachistocleis matogrosso* is today counted as *E. bicolor*, which is in both lists. The marks were made by one herpetologist. The licence of AnuraSet is CC0 in the paper and CC BY 1.0 on Zenodo, not CC BY 4.0. And the two models know fewer than one in five frogs of Southeast Asia.

# Test 30: a user who answers yes or no. Rules, written before the run

31 December 2026, 03:13, after the result of Test 29 was known: ten examples are not enough for a rare frog that no big model knows. But nobody would stop at ten examples. A program can show the pieces it is unsure about, and the user says yes or no. How many answers does it take? The idea is not ours, it is called active learning, and others have used it with Perch ([Dumoulin and others 2025](https://arxiv.org/abs/2505.03071)).

**Data** as in Test 29: the same 29 frogs, places, pieces, 20 draws, and the same nights for teaching and for the test. The user only sees the teaching nights. Every score is measured on the other nights.

**The user** starts with one example, a random piece with the frog. Then the program shows ten pieces per round, for ten rounds, so 100 answers. The answers come from the experts' marks (yes if at least 0.3 seconds of the piece are covered; pieces that are touched less are never shown). So our user makes no mistakes, a real one does.

**The program** learns anew after every round, with the recipe of Test 29 (Perch 2.0, logistic regression, C = 0.05). It learns from the example, all answers so far, and 50 random pieces of the teaching nights that count as "no" without being asked about. Some of these do hold the frog; a real program could not know that either. Answers and the example count three times as much as these 50, as in Listen. The ten pieces of the next round are the five with the highest score and the five closest to the line between yes and no, all not answered yet.

**The rival:** the same program and the same number of answers, but the pieces are picked at random. **For comparison:** the ten examples and 50 sure counter-examples of Test 29, on the same test pieces.

**Score** as in Test 29, after 10, 20, 50 and 100 answers: the share of the pieces with the frog that are found where eight of ten shown are right (read from the test), average precision, and the AUC inside the minutes. A frog passes with at least half of its pieces and an AUC inside the minutes of at least 0.75 (where there are at least 30 pieces of both kinds).

**What counts**
1. *It works for unknown frogs* if with 50 answers at least two of the three pass. With 100 answers the same is counted, as a second result.
2. *Asking about the right pieces helps* if with 50 answers the program finds on average at least 10 points more of the pieces than with 50 random ones (mean over the 29 frogs), and the 95% interval over the frogs lies above zero.

**Known weaknesses, said now:** the same recordings as in Test 29, so this is no independent proof of anything said there. Brazil and not Asia, the same microphones for teaching and test, three unknown frogs, and a user who is always right.
