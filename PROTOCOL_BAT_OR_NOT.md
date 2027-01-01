# Tests 32 to 34, the rules

Three short tests on the evening after Test 31, each written before its own run. They are saved here together with the results, so that the rules came first is our word.

## Test 32, the rules (written 1 January 2027, 20:44, before any score of this test was computed)

**Why.** Test 31 showed that after 100 answers Listen takes about 15% of the marked bats nobody has answered for "not a bat". A count in the table is honest, but it does not find them. Two cheap ways might.

**Recordings and user:** the 6,000 passes of Tests 20 and 31, each of the three sites a survey of its own, a user who answers like the expert marks, 20 runs per site. These recordings have been used in Tests 17, 20 and 31, so this is no fresh data set.

### Part A: a second look at the pile, most bat-like first
1. 100 random answers. Listen's classifier learns "bat" or "not a bat".
2. The pile: every unanswered pass it takes for "not a bat" (chance of a bat below one half).
3. The user goes through the pile from the most bat-like pass down.

**Main number:** the share of the bats in the pile that lie in its first quarter. By chance it would be 25%.
**Yes, if** at each of the three sites the mean over the runs is at least 60%.
Also reported: the first tenth, the first half, how many passes a quarter is, and the order by loudness (signal to noise) is left out because the data file does not hold it.

### Part B: which passes should Listen ask about?
1. At each site half of the passes are put aside by chance as the test, nobody answers them.
2. In the other half 25 random answers, then 75 more, in rounds of 15: either at random, or the passes Listen is least sure about (chance closest to one half).
3. Both programs then judge the test half.

**Main numbers:** marked bats taken for "not a bat", and the others taken for a bat, both on the test half.
**Yes, if** at each site the least-sure way loses at least 4 points fewer bats than the random way, and takes at most 4 points more of the others for bats.
Also reported: the same after 200 answers.

If one part fails, that is published the same way and is not built.

## Test 33, the rules (written 1 January 2027, 20:53, before any score of this test was computed)

**Question.** Does Listen tell bats from insects and noise better when it also uses what it already knows and ignores: how clear the calls are, and what else is heard around them?

**Truth.** A bat = a pass under a bat mark in time and at the right pitch (3 kHz margin, as in Test 17). No bat = no mark, or insects only. Passes under a bat mark at another pitch are left out: on pictures most of them are not clear bats (Test 32). An unmarked pass can still be a bat nobody marked.

**What is added** (all of it computed without any answer, so every user has it)
- *Clear*: number of calls (log), loudness of the calls, time between calls (log), Listen's own flag "unclear".
- *Around*: from all passes of the same recording: how many lie within 60 seconds (log), how many of these have clear calls at about the same pitch (3 kHz), which share of the whole recording's passes sits at about the same pitch (2 kHz), and how many minutes of the recording have a pass at that pitch (share).

**Development, site BP1 only.** Recipes: Listen as it is; plus *clear*; plus *around*; plus both; each new block counted 3 times (as the other measurements) or 30 times. Chosen is the one with the best AUC after 100 random answers, 20 runs.

**Confirmation, sites BP2 and BP3, once, with the chosen recipe.** 20 runs each. Error = mean of "bats taken for no bat" and "others taken for a bat", on all unanswered passes.
**Yes, if at both sites** the error after 100 answers falls by at least 2 points, and after 25 answers it does not rise by more than half a point.

Species naming is not touched by this. If the answer is yes, it goes into Listen only as the judge over "not a bat", and the tests for species must stay as they are.

## Test 34, the rules (written 1 January 2027, 20:59, before any score of this test was computed)

**Why.** "Not a bat" is one answer, a library holds dozens of bats. When Listen is unsure which bat it hears, the bats share the votes and "not a bat" can win with a quarter of them. Reviewers of Test 31 measured with the app's own code that 20 to 58% of the marked bats were lost when a library was loaded or the answers were lopsided, against about 15% in Test 31.

**The change.** A pass is taken for "not a bat" only if that is more likely than all bats together (at least one half). Otherwise Listen suggests the likeliest bat. One change, no setting to choose.

**How it is tested.** With the app's own code (engine.Survey.suggest), on the 2,000 passes of each of the three sites, old and new rule on the same answers.
- Bats get their kind from the expert marks: *Pipistrellus stenopterus*, *Rhinolophus sedulus*, and stand-in names for the sound types.
- With the library of 47 species (741 passes), and without one.
- Answers: 25 random, 100 random, 30 times "not a bat" and 10 bats, 75 times "not a bat" and 25 bats.
- 4 runs each.
- Bat = marked, and at the right pitch (as in Tests 32 and 33). No bat = no mark, or insects only.

**Numbers.** Bats lost = bats taken for "not a bat". Noise kept = no bat, and not taken for "not a bat". Error = mean of the two.

**It goes into Listen if**
- with the library, the error falls by at least 3 points on average over sites and ways of answering, and it falls or stays (within 1 point) for each way of answering, and
- without a library, the error does not rise by more than 1 point for any way of answering.

The recordings are the same as in Tests 17, 20, 31, 32 and 33.

## Put right afterwards (1 January 2027, after the tests)

The rules above stay as they were written. Two places in them need a word:
- Test 33 says "on pictures most of them are not clear bats (Test 32)". The pictures belong to Test 31.
- Test 34 says that reviewers measured losses of 20 to 58%. These runs are not in this repository. The 20% is the mean after 25 random answers with a library. The 58% is one of three single runs (29, 58 and 68%) with only three bats named and ten passes marked "not a bat". A second reviewer got 60% on average in 12 runs of that case. The published table of Test 34 does not hold it. `tools/early_answers.py` runs it again, 12 times for each site: 54% are lost without a library and 46% with one.
