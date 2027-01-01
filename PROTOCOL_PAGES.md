# Test 31, the rules (written 1 January 2027, before any score of this test was computed)

**Question.** On the evenings of Test 17 about half of what Listen finds is no bat, and its user has to answer for every pass or group. Can Listen put what is
probably no bat on pages of 40 pictures, so that the user looks over a page, marks the few bats on it and clears the rest with one button?

Where the idea comes from: with camera traps the most common classes (blank, human, cattle) are often accepted in bulk, at a careful threshold and after a look at many
examples, so that the human time goes to the rest. What is tested here is stricter: a person sees every picture. (This paragraph was reworded after the run, the rules were not.)

**Why not the filter of Test 20 again.** That one was ready-made, worked without the user, and missed its mark. Here the program learns only from the answers
given in this survey, and a person sees every picture before it is cleared.

**Recordings.** The 6,000 passes of Test 20: 1,000 under bat marks and 1,000 without (no mark, or insects only) from each of three oil palm plantation sites in
Jambi, Sumatra (Darras et al. 2021, CC BY). They have been used in Tests 17 and 20, so this is not a fresh data set. Each site is a survey of its own here, and nothing is learned from another site.

**The user.** Answers as the expert marks say. A pass without a mark can be a bat nobody marked (about 14 in 100, Test 17), so "no bat" below means "without a bat mark".

**One run**
1. 25 random passes of the site get an answer (more, one by one, until there are at least 3 of each kind).
2. Listen's own classifier (Perch plus measurements, as in `engine.Survey.suggest`) learns "bat" or "not a bat" from the answers so far.
3. The 40 passes least likely to be a bat form a page. The user marks the bats on it, the rest is cleared, all 40 count as answers from then on.
4. Back to 2, until a page holds more than 4 bats. That page is not counted as cleared, and the run ends.

20 runs per site, each with other random first answers.

**Main numbers, per site, mean over the runs**
- *Cleared*: of all passes without a bat mark that had no answer at the start, the share that was cleared on pages.
- *At risk*: of all bat passes that had no answer at the start, the share that lay on cleared pages. That is what is lost if the user overlooks every single one.

**It goes into Listen if at each of the three sites**
- at least 60% are cleared, and
- at most 5% of the bats are at risk, and
- at least 10 points more are cleared than by the plain rule "no clear call first" (Listen already knows that without learning), in the same pages with the same end.

**Also reported, no pass or fail**
- The same pages with the measurements alone, without Perch.
- A tired user who overlooks every second bat on a page, and so teaches the program wrong.
- How far the groups Listen has today would get a user who knew everything: the share of "no bat" in groups of 10 or more with at most one bat in ten.
- Today's tables already leave out passes that only Listen takes for "not a bat". How many bat passes does that cost after 25, 50, 100 and 200 random answers?

If it fails, that is published the same way and nothing is built.
