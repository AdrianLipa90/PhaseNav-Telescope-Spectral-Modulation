# Project Contract

## Language
The repository is maintained 100% in English. Source code, comments, tests, reports, issues, commit messages, monograph text, and project documentation use English.

## Canonical information/intention operator

\[\kappa = \frac{\ln 2}{24\pi}\]

Numerical value used by the implementation: `0.009193150006360484`. This constant is not a tunable classifier weight.

## Evidence discipline
Project artifacts distinguish implemented mechanisms, equations, measurements, test outcomes, and validation status. No unsolicited interpretation is added. Any interpretation, when explicitly requested, must be marked `INTERPRETATION`.

## Repository maintenance
Every meaningful development round updates the repository together with relevant tests, reports, manifests, provenance, and the monograph.

## Monograph
`monograph/main.tex` and its chapter sources are maintained as first-class project artifacts. The compiled PDF is a generated release artifact and must stay synchronized with the LaTeX source.

## Validation status ladder
`CONCEPT -> IMPLEMENTED -> NUMERICALLY_VALIDATED -> SYNTHETIC_VALIDATED -> REAL_DATA_INJECTION_VALIDATED -> BLIND_HOLDOUT_VALIDATED -> INDEPENDENTLY_REPLICATED`.

A demonstrated example is recorded as a demonstrated example. Generality is not inferred without a general test or proof.
