# Test 35, the rules (written 1 January 2027, 21:17, before any score of this test was computed)

**Question.** Can the bats of a whole night be counted from a few hundred random answers, with an honest plus and minus, instead of answering every pass?

**Why it should work.** The passes to answer are drawn at random from the night. Then the share of bats among the answers is an estimate of the share in the whole night, whatever the program thinks of them. Nothing is cleared unseen and no model can spoil it. The method is old and not ours; Navine and others did it for birds with a set number of clips per species (2024, Frontiers in Bird Science).

**What was seen before.** An AI agent of the project tried it on site BP1 the same evening and proposed the limits below. It also knew that the nights of BP2 and BP3 hold 12 to 59% bats. Nothing else about these two sites was computed.

**Recordings.** All passes Listen found at sites BP2 and BP3 (Test 17, Darras et al. 2021, CC BY, 192 kHz recordings only). A night = one site, noon to noon. Nights with fewer than 1,000 passes are left out.
**Truth.** A bat = a pass touched by an expert's bat mark. So this tests the counting, not the experts.

**One run**
1. The user answers random passes of the night, 100 at first, then ten at a time.
2. After every ten: the 95% interval of the share (Wilson, with the correction for a night that is not endless), times the number of passes.
3. Stop when the half width of the interval is at most 20% of the estimate.

200 runs per night.

**Yes, if**
- at every night the truth lies inside the interval in at least 90% of the runs (the stopping rule looks again and again, so less than 95% is expected), and
- the middle one of the nights needs at most 350 answers (median of the runs).

**Also reported:** answers needed for each night, the error of the estimate, the same with 10% and 30% instead of 20%, and what happens when the user is wrong in one of twenty answers.

If yes, it is worth building into Listen as "Count this night". It counts bats or kinds of bats. It never says that a rare kind is not there.

## Put right afterwards (1 January 2027, after the test)

The rules above stay as they were written. Two sentences in them are not right:
- *Navine and others* did something close, not the same. They draw the clips to check from groups sorted by the program's score. Here every pass has the same chance.
- "12 to 59% bats" was the agent's own count of six nights. By the definition of this test the eight nights hold 12 to 66%.
