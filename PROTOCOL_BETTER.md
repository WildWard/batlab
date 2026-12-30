# Tests 19 and 20, the rules (written 30 December 2026, before any of these runs)

Test 18 gave the number to beat: at places 5 km or more from every training place, Listen names the right species for 45% of the recordings
(41 to 49) and the right genus for 81%. Test 17 (still running while this is written) showed something else: 45 hours of rainforest evenings hold about
46,500 "passes", and more than half of them have no expert tag. Most of those we looked at were insects. These two tests ask whether both can be made better.

## Test 19: naming the species at a new place

**Data and folds:** exactly those of Test 18: 590 library recordings, 47 species, names within 5 km joined to 15 places, 5 seeds x 5 folds, scored on recordings
whose species is in the training fold. Calls are measured with the version of 30 December (the tone rule was repaired today; that is a repair, not a candidate).

**Candidates (this list is closed):**
- What Perch hears: (a) as now, slowed 12x; (b) cleaned first: the steady noise of each pitch is measured and removed; (c) cleaned and slowed 24x; (b+c) the average of both.
- What is taken from Perch: its summary (as now), the strongest answer of each feature over time and pitch, or both side by side.
- The classifier: (1) Listen's own; (2) the same after weakening the directions in which recordings of ONE species differ between training places;
  (3) shrinkage discriminant analysis; (4) Listen's own times a frequency rule: how likely the measured frequency and the constant tone are for each species, learned from the training recordings only.

**No choosing with hindsight:** inside every outer fold the candidates compete in an inner 4-fold test, split by place, on the training recordings only. The winner
is trained on all training recordings and then sees the test places once. The score of this whole procedure is the result. The scores of the single candidates on the
outer test are printed too, marked as hindsight.

**Intervals:** over recordings, as in Test 18, and over places, because recordings from one place resemble each other. The difference to today's recipe is paired.

**It goes into Listen if** the gain is at least 3 points, its interval over recordings lies above zero, it is not more than 1 point worse than today's recipe on
Kevin Darras's evenings (Test 17, part 2, 10 labels), and it is at most twice as slow. Otherwise Listen stays as it is and the result is written down.

## Test 20: is it a bat at all?

**Idea:** a small ready-made classifier inside Listen that sets aside what is probably not a bat, from the first minute, before any label. It is trained on the expert tags
of Darras, Yusti, Huang, Ilham and colleagues (CC BY, credited in the app).

**Data:** passes of Test 17 from the 192 kHz recordings. Bat = at least half covered by bat tags and touched by no other tag. Not a bat = no tag, or only insect tags. Up to 1,000 of each per place, random, fixed seed.

**Score:** train on two places, test on the third. The threshold is set on the two training places so that 97% of their tagged bat passes stay. Reported at the third place:
the share of tagged bats that stays, and the share of the others that is set aside.
Then a test on something completely different: the 590 library recordings (47 species, other countries, other recorders, 250 to 500 kHz). What share of their passes with clean calls stays?

**It goes into Listen if** at every one of the three places at least 95% of the tagged bats stay, at least 40% of the others are set aside, and at least 97% of the library passes with clean calls stay.
Nothing is ever deleted: what is set aside is a group of its own that the user can open, count and correct.

**Known weakness, said now:** a pass without a tag can be a bat nobody tagged. A random 100 of the set-aside passes without a tag are looked at as pictures, and the bats among them are counted.
The looking is done by an AI, not by a bat expert.

## Test 21: after naming a few bats at the new place (added 30 December 2026, before its run)

**Why:** Tests 18 and 19 ask what the program can do alone. Listen promises something else: it learns the bats of a place from its user. That was never measured on species.

- Every one of the 15 places of Test 18 is the new place once. The library is everything from the other places.
- Species with at least 4 recordings at the new place take part, whether the library knows them or not. At k = 0 an unknown species counts as wrong, as it would for a user.
- Per draw three recordings of each species are the pool a user could name; the user names k = 0, 1, 2 or 3 of them (weight 3, as in Listen). All other recordings of these species from this place are the
  test, the same ones for every k. 20 random draws per place.
- Score: right species, and right species among the first three suggestions (Listen shows three buttons). Averaged per recording. Intervals over recordings and over places.
- Compared with the same labels without any library.
- Reported next to it: only test recordings made on another day than every named recording of their species, because recordings of one evening can be the same animal or the same group.
- Test 19 also prints how often the right species is among the first three.
