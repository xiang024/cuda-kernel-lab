# Invalid performance session

This session overlapped the final racecheck/synccheck validation process.
Its timings are contaminated and must not be used for performance comparisons,
charts, best-kernel selection, or resume claims. Correctness checks still passed.

The valid final comparison is recorded in `../session_final/`. The experiment
scripts now share an advisory GPU lock to prevent this scheduling mistake.
This directory is retained only as an explicit excluded experiment record.
