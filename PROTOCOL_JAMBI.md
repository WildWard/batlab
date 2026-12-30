# Test 17, the rules (written 30 December 2026, before any result was seen)

**Question.** Listen promises two things to someone with a new survey: it finds the bat passes, and it learns the survey's bats from the
labels the user gives. Both were only ever tested on short library recordings. Do they hold on real rainforest evenings?

**Recordings.** ecoSound-web collection 34 (Jambi, Sumatra; Darras, Yusti, Ilham and colleagues; CC BY): 106 recordings, 45.3 hours, three
places (BPC1 to BPC3), passive recorders and point counts, 192 kHz (two files at 352.8 kHz). 3,971 tags by three people. Nothing above 96 kHz can be heard in
192 kHz files. The tags name two species (*Pipistrellus stenopterus*, *Rhinolophus sedulus*), sound types ("B bat call", "C bat call",
"G bat call") and insects. A sound type is not a species: this is a test of telling this survey's voices apart, not of naming species.

**Program.** WildWard Listen 0.6.0 as it is: its pass finder with fixed settings, its call measurements, Perch 2.0 embeddings, its classifier
(`engine.Survey.suggest`: Perch plus measurements, logistic regression, C = 0.05). Nothing is tuned on these recordings.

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
