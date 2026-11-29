# Generalization-readiness audit: guitar-to-tab

## Current conclusion

The project has **not** yet demonstrated general-purpose exact string/fret accuracy above 80%. The three personal recordings cleared 80% after per-song supervision from their supplied tabs; keep them development-only. The frozen EGDB results remain unchanged and are not used to tune this work.

The next safe development base is GuitarSet's already-local 1.1.0 corpus, with a new deterministic grouping manifest at [`eval/guitarset-grouped-split-v1.json`](../eval/guitarset-grouped-split-v1.json). The manifest contains basenames and audio/annotation SHA-256 hashes only; the source corpus remains outside the repository.

## Data leakage finding

The local GuitarSet corpus has 360 audio/JAMS pairs, six session/player IDs (`00`–`05`), 30 tune/tempo/key groups, and both `comp` and `solo` takes. Every one of the 30 tune groups appears for every session (12 recordings per group: six sessions × two take types).

That matters for the existing sessions `00`–`02` versus `03`–`05` split: it is a useful **unseen-player** check, but it reuses the same tune groups on both sides. It does not, by itself, show generalization to unseen songs. Prior reports have also examined the corpus, so no GuitarSet subset here should now be described as a blind final test.

## Deterministic development split

The new manifest hashes each input and groups all session/take variants by tune core. Within each of five tune families, a stable hash order assigns four tune groups to development training, one to validation, and one to a crossed holdout. The crossed holdout combines sessions `03`–`05` with tune groups disjoint from train and validation.

| Role | Sessions | Tune groups | Recordings | Status |
| --- | --- | ---: | ---: | --- |
| Train | `00`–`02` | 20 | 120 | Suitable for fitting development models |
| Validation | `00`–`02` | 5 disjoint groups | 30 | Suitable for model selection within this development corpus |
| Prospective crossed holdout | `03`–`05` | 5 disjoint groups | 30 | Player- and tune-disjoint by construction, **but not blind** because GuitarSet has already been studied |
| Unused cross-combinations | Remaining pairs | — | 180 | Keep out of these roles unless a new protocol assigns them |

The five families are `BN`, `Funk`, `Jazz`, `Rock`, and `SS`; the exact tune-to-role assignment and source hashes are in the JSON manifest. Do not change split assignments after scoring without versioning the split.

## Existing evidence to keep distinct

- Personal-song supervised calibration: development-only, tab labels used per song; reported separately in `results/user-recording-tab-comparison.md` outside this repository.
- GuitarSet end-to-end: prior report [`guitarset-end-to-end.md`](guitarset-end-to-end.md), with 60 short excerpts and held-out players. It is historical evidence, not an untouched blind test. Its note, frame, and tab metrics answer different questions and must not be conflated.
- EGDB clips 216–240: frozen external audit. Preserve the existing report and aggregates; do not tune on those clips or fold the clip-233 diagnostic into them.
- GitHub gallery: the three-user-song run completed successfully on 12-second excerpts (GitHub Actions run [46260370360](https://github.com/romankolov/mtab/actions/runs/46260370360), artifact `user-song-galleries-small`). It is a smoke/showcase run and does not score against reference tabs.
- New grouped validation summary: [`eval/guitarset-grouped-validation-summary.json`](../eval/guitarset-grouped-validation-summary.json) records the conditional fingering probe and 30-excerpt end-to-end run separately, with hashes and caveats.

## First grouped development probe: oracle-note fingering

A first fixed-configuration classifier was fit on the 120 train recordings (22,724 reference notes) and evaluated on the 30 tune-disjoint validation recordings (5,960 playable reference notes). It receives reference pitch/onset/duration and therefore measures **conditional string choice only**, not note detection or full audio-to-tab. For a fixed reference pitch, exact string implies the corresponding exact fret under standard tuning.

| Validation method | Correct strings / playable notes | Micro accuracy | Macro per-recording accuracy | Recordings at ≥80% |
| --- | ---: | ---: | ---: | ---: |
| Lowest-fret legal-string baseline | 3,122 / 5,960 | 52.38% | 44.23% | — |
| Context-only classifier | 4,741 / 5,960 | **79.55%** | **75.26%** | 13 / 30 |
| Audio-spectrum-only classifier | 2,612 / 5,960 | 43.83% | 44.49% | — |
| Audio spectrum + context | 4,648 / 5,960 | 77.99% | 74.40% | 12 / 30 |

This is useful diagnostic progress, but it is **not** an 80% release result: it is oracle-note conditional accuracy, not end-to-end F1, and the mean/macro result is lower than 80%. The first handcrafted spectral features did not improve on context alone, so they should not be promoted as-is. Details and per-recording rows are in `/home/user/work/gs/generalization-v1/oracle-note-probe.json`.

### Passing learned costs through the production fingering solver

I exported the context-only and audio-plus-context costs to the existing beam-search example and evaluated them on the same 30 validation recordings with oracle notes, partial assignment enabled. There were 5,960 reference notes; the solver assigned 5,949 (99.82% coverage). The values below are exact string/fret position F1 derived from correct assignments, reference count, and assigned prediction count; they are still conditional on perfect reference note events.

| Cost source | Weight λ | Correct positions | Conditional exact-position F1 | Position accuracy among assigned |
| --- | ---: | ---: | ---: | ---: |
| Production solver, no learned costs | — | 4,643 | 77.97% | 78.05% |
| Context-only learned costs | 0.25 | 5,143 | **86.37%** | **86.45%** |
| Audio + context learned costs | 0.50 | 5,138 | 86.29% | 86.37% |

This is a promising **+8.40-point conditional improvement** for the context-only cost at λ=0.25, with unchanged coverage. The current audio features did not improve on context alone. Treat λ as a development choice, not as an independently validated setting.

### End-to-end audio-to-tab on the same validation groups

The small checkpoint was then run on 10-second excerpts from those 30 validation recordings (no GuitarSet fine-tuning, standard tuning/capo 0, partial fingering). This evaluates the whole pipeline but uses a different time window from the full-recording conditional probe above.

| Metric | F1 |
| --- | ---: |
| Multi-pitch frames | 73.72% |
| Pitch + onset notes (50 ms tolerance) | 76.01% |
| Tab-position frames | 53.68% |
| Tab + onset notes (50 ms tolerance) | 57.28% |

The **57.28% tab-plus-onset note F1** is the most direct end-to-end string/fret result in this run. It is well below the 80% gate. In per-recording macro averages, solo takes had higher pitch/onset F1 than comp takes (77.38% vs. 71.35%), but their tab-position frame F1 was essentially the same (52.89% vs. 52.97%); this is another sign that position selection remains a separate bottleneck. The `SS` tune family was particularly weak on tab-position frames (27.30% macro F1 across six clips), so it merits targeted error analysis. These are descriptive results on only three sessions and are not a new benchmark claim.

The gap from oracle-note fingering is suggestive that note proposals also matter; the two probes use different windows, so do not subtract their scores as a formal decomposition. Full report: `/home/user/work/gs/generalization-v1/end-to-end-validation.md`; manifest: `/home/user/work/gs/generalization-v1/validation-audio-manifest.json`; a compact provenance/results record is [`eval/guitarset-grouped-validation-summary.json`](../eval/guitarset-grouped-validation-summary.json).

## Next execution steps

1. Keep the grouped split and current results as a reproducible development baseline; never tune the crossed holdout or frozen EGDB clips.
2. Improve the end-to-end note proposal on train/validation: candidate-note recall, pitch/onset F1, and error breakdown by solo/comp. Test the fingering reranker only on aligned retained notes as a separate diagnostic.
3. Keep context-only λ=0.25 as a candidate, not a shipped choice; test structured position continuity and new onset-synchronous acoustic features using train/validation only.
4. Acquire a new licensed source or record and manually verify songs/performers not used for feature or threshold choices before claiming independent performance.
5. For the first usable scope, require known six-string tuning/capo and a single-guitar recording or stem. Treat full-mix separation as a separate mode and benchmark it separately.
6. Release gate: with one fixed pipeline and threshold, reach at least 80% exact string/fret F1 on every song in a new locked test set, with note/onset and coverage reported alongside it; verify exports are playable and parseable.
