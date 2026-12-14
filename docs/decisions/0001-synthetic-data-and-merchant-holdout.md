# ADR 0001: Synthetic data, split by merchant

**Status:** accepted

## Context
Real card descriptors are personal financial data. I can't publish them, and anything I could legally collect would be small and skewed toward my own spending. I need a dataset that is public, reproducible and large enough to fine-tune on.

## Decision
1. Generate descriptors from a hand-built catalog (136 merchants, 22 categories), using a noise model of well-known descriptor patterns: processor prefixes, reference codes, store numbers, the ~25-character name-field limit, location and phone suffixes, abbreviations, typos and case changes.
2. Tag every row with the transforms applied, so evaluation can be sliced by noise type.
3. **Hold out ~20% of merchants per category** as `test_unseen`. Train, valid and `test_seen` share merchants; `test_unseen` shares none.
4. Drop any eval descriptor that appears verbatim in train (leakage guard, covered by a unit test).
5. **Hold out a second, disjoint merchant set as `valid_unseen`** (one merchant from each category that can spare one, 12 in total). It is used only to choose the checkpoint and the number of iterations. In v1 I chose checkpoints by looking at `test_unseen`, which quietly turned the test set into a validation set. v2 fixes that, and the v1 numbers are archived, not reported.
6. Add a small hand-written `hard_cases` set for the confusions synthetic noise doesn't produce on its own, such as same brand with different products.

## Consequences
- Fully reproducible: `mnorm data --seed 42` rebuilds every split byte for byte.
- Results overstate real-world accuracy. The noise model is my approximation, and the README says so.
- Validation loss on the seen-merchant `valid` split keeps falling long after unseen-merchant accuracy peaks (in v1 the loss reached 0.003 while `test_unseen` dropped from 31% to 23%). Loss on seen merchants is the wrong signal for early stopping. `mnorm sweep` scores every checkpoint on `valid_unseen` instead.
- `test_seen` and `test_unseen` answer different questions. I report both, and treat `test_unseen` as the headline.

## Alternatives considered
- **Random row split:** rejected. The same merchant would appear in train and test, and accuracy would mostly measure memorization.
- **LLM-generated descriptors:** rejected for the first version. It's harder to control and tag, and it risks testing the generator model against itself.
