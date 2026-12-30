# Test 17, the rules (written 30 December 2026, before any score of this test was computed; a small trial by an AI agent of the project came first, see the amendment)

*The title said "before any result was seen". That left out the small trial (description corrected on 30 December 2026, before the scores were computed).*

**Question.** Listen promises two things to someone with a new survey: it finds the bat passes, and it learns the survey's bats from the
labels the user gives. Both were only ever tested on short library recordings. Do they hold on real evenings in the field? The three places are
one oil palm plantation, at least 600 m apart, not forest ([Darras et al. 2021](https://doi.org/10.1002/ece3.8356)) (description corrected on 30 December 2026, the last time after the scores; the rules are unchanged).

**Recordings.** ecoSound-web collection 34 (Jambi, Sumatra; Darras, Yusti, Ilham and colleagues; CC BY): 106 recordings, 45.3 hours, three
places (BPC1 to BPC3), passive recorders and point counts, 192 kHz (two files at 352.8 kHz). 3,971 tags by three people. Nothing above 96 kHz can be heard in
192 kHz files. Only two species have more than one tag (*Pipistrellus stenopterus*, *Rhinolophus sedulus*). The rest are sound types ("B bat call", "C bat call",
"G bat call"), insects and a few names with one to nine tags each, three more species among them (description corrected on 30 December 2026, before the scores were computed). A sound type is not a species: this is a test of telling this survey's voices apart, not of naming species.

**Program.** WildWard Listen 0.6.0: its pass finder with fixed settings, its call measurements, Perch 2.0 embeddings, its classifier
(`engine.Survey.suggest`: Perch plus measurements, logistic regression, C = 0.05). The passes were found and measured with the program as it was at 15:17 that day,
before the last repairs to the constant-tone rule (description corrected on 30 December 2026, before the scores were computed). Nothing is tuned on these recordings.

## Part 1: does it find the bats?
- Unit: one expert bat tag of 0.3 s or longer that is not marked uncertain (Rhinolophus tags of any length).
- Found = at least one Listen pass overlaps the tag in time and its frequency (peak or characteristic) lies inside the tag's box, 3 kHz margin.
- Reported: share found, per class and per recorder type, with 95% intervals from resampling recordings (not tags).
- We do not know that the experts tagged every bat, so passes without a tag are counted and reported, but **not** called false.

## Part 2: does it learn from a few labels?
- A Listen pass gets a class when at least half of it lies in tags of exactly one class whose box holds its frequency, 3 kHz margin. Passes that match no class
  or more than one are left out, and the number left out is reported.
- Classes: B, C, *P. stenopterus*, insect, and *R. sedulus* if at least two places have 10 or more passes of it. At most 150 passes per class and
  place (random, fixed seed), so no single evening decides the result.
- Train on two places, test on the third, each place in turn. The user gives k = 1, 2, 5, 10, 20, 40 labels per class, taken from as
  many different recordings as possible. 20 random draws per place and k.
- Score: balanced accuracy (mean over classes of the share right). Intervals from resampling recordings.
- Compared with, on the same draws: (a) call frequency alone (the simple rule a person would use), (b) all call measurements without
  Perch, (c) guessing.
- **Main result, fixed now:** balanced accuracy at k = 10. "It learns" = clearly above guessing. "It is worth it" = better than frequency
  alone by at least 5 points, interval of the difference above zero.
- Also reported: how often it is right when its shown confidence is 70% or more, and the confusion table.

**What would count against us, and gets published the same way:** less than 70% of tags found in Part 1, or no gain over frequency alone in Part 2.

---
# Amendment, 30 December 2026, still before any score was computed

A reviewer (an AI agent working in the same project) had tried a miniature of this test on the 18 point counts of BPC1 the same day, before these rules were
written. Its numbers were known when this amendment was made, and they are the reason for it:
- With labels matched by time **and** frequency, a plain frequency rule beat Listen by about 14 points; with labels matched by time only the two tied. A match that demands
  the right frequency throws out exactly the passes where the frequency was measured wrongly, so it favours the frequency rule.
- About half of the passes in the pilot had no tag. Sorting bats from everything else is most of a user's work, and the first version did not test it.

Changes:
1. **Matching is by time only** for the main scores: a pass gets the class of the tags it overlaps when they are all of one class and cover at least half of the pass.
   The time-and-frequency version is reported next to it, for Part 1 and Part 2.
2. **Part 3, new, as important as Part 2: bat or not?** Passes with a bat tag against passes without any tag or with an insect tag (at most 300 of each per place). Train on two
   places, test on the third, with 10, 25, 50 and 100 labelled passes, half and half, 20 draws. Score: the chance that a tagged bat pass is ranked above
   one of the others (AUC). Same rivals. An untagged pass can still be a bat nobody tagged, so this score is a lower limit.
3. **"Better than frequency"** now means: at least 5 points on average **and** the same direction at all three places. Three places in one oil palm region are a
   description of this survey, not proof for others.
4. The two recordings at 352.8 kHz count in Part 1 only: Perch would hear sounds in them that no other recording holds.

Also said in advance: the recordings were on our disk before these rules existed, and the BPC1 point counts (used in the pilot) are scored with the rest; the
result without them is reported too. If the frequency rule wins, that is the headline, and Listen changes: frequency first for telling
sound types apart, Perch for what it is better at.
