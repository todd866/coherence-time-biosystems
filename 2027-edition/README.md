# Coherence Time · 2027 working edition

[Read the six-page paper](coherence_time_2027.pdf) · [LaTeX source](coherence_time_2027.tex) · [2026 edition](../2026-edition/) · [Version of record](https://doi.org/10.1016/j.biosystems.2026.105755)

**When does a biological clock tick?** This edition treats a tick as a durable addition to a local record. A population can move through many configurations between ticks. The central question is how much coordination can be achieved in that interval.

## Read alongside Lean

| Page | Result | Where the assumptions enter |
|---|---|---|
| 1 | [interval, strict_tick, incompatible](../formal/RegistrationHorizon.lean) | Records preserve earlier entries. Two incompatible records need no common chronology. |
| 2 | [commit_antimono_dwell, same_coherence_distinct_offsets, unbounded_iff](../formal/CoherenceTime.lean) | The detector receives deviations as inputs. The participation bound uses a particular covariance family. |
| 3 | [dyadic, frozen_hit, repetition_cap](../formal/RegistrationHorizon.lean) | One acceptable pattern, uniform binary coordinates, fresh independent attempts versus a frozen draw. |
| 4 | [depth_cost, three_minimum, free_hold](../formal/RegistrationHorizon.lean) | Every scheduled attempt is charged in the bound. The reversible control has zero loss by construction. |
| 5 | [Numerical reconciliation](../FORMAL.md) | Archived [topology](../results/fig1_topology.json), [waiting times](../results/fig2_conditional_exp.json) and [neural example](../results/analytical_tables.json) are numerical evidence. |
| 6 | [Verification script](../formal/verify.sh) | Lean checks the stated propositions. Physical interpretations and the proposed biological comparison remain open. |

## Reproduce from the repository root

Use Lean 4.36.0 through elan, Bash, Python 3 and pdfLaTeX with Latin Modern and the packages listed in the source. The proof files use no Mathlib. Set LEAN to the executable path for a non-elan installation.

```sh
ELAN_TOOLCHAIN=leanprover/lean4:v4.36.0 bash formal/verify.sh
python3 2027-edition/check_examples.py
cd 2027-edition
pdflatex -halt-on-error coherence_time_2027.tex
pdflatex -halt-on-error coherence_time_2027.tex
```

The verifier reports 72 axiom audits across the two Lean files. The independent Python check enumerates words for 12 small cases and checks 70 dyadic deadline cases with integer arithmetic. The counts refer to different checks.

The 2027 label identifies a working edition. Cite the journal article for the original study and include the Git revision when referring to these extensions.
