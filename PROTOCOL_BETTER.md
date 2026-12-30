# Tests 19 and 20, the rules (written 30 December 2026, before any of these runs)

Test 18 gave the number to beat: at places 5 km or more from every training place, Listen names the right species for 45% of the recordings
(41 to 49) and the right genus for 81%. Test 17 (still running while this is written) showed something else: 45 hours of evenings in oil palm plantations hold about
46,500 "passes" (description corrected on 30 December 2026, before the scores of Tests 19 and 20 were computed), and more than half of them have no expert tag. Most of those we looked at were insects. These two tests ask whether both can be made better.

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

## Test 22: giving the user's own labels their due (added 30 December 2026, after Test 21 was read and before this run)

**Why:** in Test 21 the few labels of the new place alone (69%, 79%, 82% after 1, 2, 3 named recordings) did better than the same labels together with the library (60%, 72%, 79%).
So Listen gives its user too little weight. But "labels alone" had an unfair advantage: every species of the place had been named, so it only had to choose among those. A real survey also holds bats nobody has named yet.

- Set-up as in Test 21, with one change: in every draw a random third of the species at the place (at least one, where there are three or more) has **not been named yet**. Its recordings stay in the test.
- Two knobs, this list is closed: the weight of a user label against a library recording (1, 3, 10, 30; today 3), and how much more likely a species becomes once it has been named in this survey
  (its probability times 1, 3, 10, 30 or 100, then all probabilities scaled back to 100%; today 1).
- For every place the pair of knobs is chosen that does best on average over k = 1, 2, 3 at the OTHER places. The score of that choice at this place is the result. 15 draws per place.
- **It goes into Listen if** the average gain over k = 1, 2, 3 is at least 3 points with an interval over places above zero, and for the species not named yet the right one is among the first three
  suggestions at most 5 points less often than today. If it goes in, Listen gets the pair that is best over all places.
- Also reported: how often a suggestion shown with 70% or more is right, before and after.

## Test 23: the same idea without hiding newcomers (added 30 December 2026, after Test 22 was read and before this run)

**Why:** Test 22 passed the first condition (+5.7 points on average, 3.5 to 10.9 over places) and failed the second: for species not named yet the right one was among the first three suggestions 24 points
less often. By its own rule it does not go into Listen. This is a second look at the same recordings, and it is reported as one.

- Set-up, draws and score as in Test 22, weight of a user label fixed at 3, as today.
- Candidates, this list is closed: a species named in this survey becomes 3, 10 or 30 times more likely; and the three buttons are either simply the three most likely, or the two most likely and,
  as the third, the most likely species that has NOT been named here yet.
- For every place, the choice is made on the other places: the candidate with the best share of right first suggestions among those that keep the species not named yet among the three buttons
  at most 5 points less often than today. If none does, Listen stays as it is there.
- **It goes into Listen if** the result over all places gains at least 3 points (interval over places above zero) and loses at most 5 points for the species not named yet.

## Test 24: frequency and sound together (added 30 December 2026, after Test 17 was read and before this run)

**Why:** in Test 17 the plain call frequency, given a fair chance (`tools/jambi_rivals.py`: nearest neighbours on the measured frequency, 73% with 10 labels per class), was as good as Listen (70%). The rules of Test 17
say what follows: frequency first, Perch for what it is better at. The two make different mistakes, so the natural step is to use both.

- **One recipe, fixed now, no knobs:** Listen's own probabilities times a frequency rule, exactly candidate (4) of Test 19: for every species, how common a constant tone is among its known calls, and how far the measured frequency
  lies from the middle of its known calls (Student t with 3 degrees of freedom, one common width for tones and one for sweeps, learned from the same training calls, 5% kept for surprises).
- Calls are measured with the version of this evening, which no longer counts echoes as calls. That is a repair, found in these recordings while looking at pictures, not by trying scores. Listen's present recipe gets the same repair.
- **Three situations:** (A) Kevin Darras's evenings, Test 17 part 2, 1 to 40 labels per class, same draws; (B) a new place with 0 to 3 named recordings per species, Test 21, 10 draws; (C) a new place without any label, the folds of Test 19.
- **It goes into Listen if** in (A) with 10 labels it is at least 3 points better than Listen today and not worse at any of the three places, and in (B) and (C) not more than 1 point worse than Listen today.
- In (A) the best simple rule is shown next to it, whatever comes out.

## Test 25: does a bigger library help at new places? (added 30 December 2026, before any of the added recordings was downloaded)

**Why:** the weakest number of the program is 45% right species at a place 5 km or more from every known one (Test 18). 48 recipes did not lift it (Test 19). What is left is more recordings from more places. In October our script kept only ChiroVox recordings with 384 or 500 kHz in the record. The library lists 883 more from Vietnam, by Neil M. Furey, Vu Dinh Thong, Vuong Tan Tu, Gábor Csorba and Dai Fukui.

**Which of them are used:** open licence (CC BY or CC BY-NC-ND, "restricted" stays out); a sure name (no "cf.", "sp", "aff." and no double names; spaces cleaned, *pearsoni* counted as *pearsonii*); a sure speed. Many were stored slowed down. The speed comes from the rate in the file, a note inside the file, or the detector's known factor (Pettersson D240x and D980: 10). It is checked per recordist and detector with bats that call at a constant tone: their tone must lie within 10% of what the same species shows in the library we have. A group that fails stays out. At most 15 recordings per species and place are used, drawn with a fixed seed.

**Question 1: do they help?** The test recordings are the 488 of Test 18, each place once, the recipe is Listen 0.6.0 as it is.
- A: the library of Test 18. B: the same plus the added recordings. Within 5 km of the test place everything is out on both sides.
- Score: right species, right genus, right one among three, averaged per recording. The difference B minus A with 95% intervals over recordings and over places (2,000 draws).
- **It counts as a gain if** the species score rises by at least 3 points and the interval over places lies above zero. Anything else is "no gain seen".
- Control: B with only as many recordings per species as A has (random, 20 draws). It tells more places apart from simply more recordings.

**Question 2: what to expect at a new place now.** Every place, old and added, is the new place once; species recorded at two places or more. This number is published next to the 45% whatever it is, also if it is lower.

**Known weaknesses, said now:** the added recordings come from other detectors and other years, so a gain mixes "more places" with "more kinds of detectors". Most are of caught bats, in the hand or in a flight tent. The 488 test recordings have been used in Tests 18, 19 and 24; nothing is tuned on them here.
