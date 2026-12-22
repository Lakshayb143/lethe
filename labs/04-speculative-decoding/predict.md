# Lab 4 predictions

Fill this in before running anything.

**Date:**
**Target / drafter:**
**Hardware:**

## Formulas you'll need

Derive each in your own words. Assume each drafted token is accepted
independently with the same probability alpha.

1. **Expected tokens produced per round** for acceptance rate alpha and draft length k.
2. **Time per round** in terms of target step time, drafter step time and k.
3. **Speedup** over plain decoding, using 1 and 2 and the cost ratio c.
4. **Best draft length** for a given alpha and c.
5. **Cost ratio** you expect from the two models' sizes (reuse lab 2's decode ceiling).

## Predictions

Cost ratio c you expect: ______ (reason:)

| alpha | k = 2 | k = 4 | k = 8 | best k |
|---|---|---|---|---|
| 0.5 | | | | |
| 0.7 | | | | |
| 0.9 | | | | |

Acceptance rate you expect for this drafter/target pair on ordinary text: ____

Measured speedup you expect at k = 4: ____

## Guesses

- Will acceptance be higher at temperature 0 or 0.7? Why?
- Does the acceptance rate drop for later positions in a draft? Why would it?
