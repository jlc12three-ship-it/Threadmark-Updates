# Threadmark overlap 14.3 research checkpoint, not released

13.6 combined Windows run 52940047374 completed successfully (all six natural 120s mixed-mono development clips, one common baseline each). Original signed 12.0 untouched; no Astropatch/non-English changes, no independent holdout predictions, no user corrections. Rates pooled, raw WER includes insertions, overlap chronological D+S excludes insertions; time-attributed misses require one-to-one timed lexical match and exclusive-word identity mapping. These are timed native research pipelines, not actual queue.

| Route | Raw WER | Overlap D+S | Overlap speaker miss | Pipeline x |
|---|---:|---:|---:|---:|
| Same-run baseline | 18.45% (462/2504) | 41.47% (265/639) | 50.08% (320/639) | 8.94 |
| Packed native | 18.29% | 40.22% | 46.32% | 7.01 |
| Verified pair suppression | 18.17% | 39.28% | 45.70% | 6.41 |
| Equal-core normal packed | 18.29% | 40.22% | 45.70% | 7.21 |
| 0.80 pitch-preserving target dilation | 18.21% (456/2504) | 39.44% (252/639) | 45.07% (288/639) | 7.02 |

Dilation AMI: 21.22% WER, 40.52% D+S, 46.41% speaker miss, 6.47x, exclusive correct 780 vs 778. MapTask: 14.73% WER, 36.67% D+S, 41.67% speaker miss, 7.67x, exclusive correctly attributed 839 unchanged. One clip AMI ES2011a still >50% speaker miss (100/190=52.63%). This is the user's interim below-50% aggregate milestone, not the original 25% or independent release gates.

13.7 same run: cross-recording acknowledgement bank (other five development recording reference-exclusive training, nested calibration, strict same-recording speaker verification) accepted no words on six real mixtures. Four calibration rejections; two accepted classifier classes rejected all isolated candidate snippets. Reject default. Do not count synthetic test as accuracy.

13.8 run 52940477827 successfully completed all six; draft-only -> one packed conditioned pass faster but speaker accuracy worse. AMI local 52.29% speaker miss vs native52.51%, WER21.67 vs21.59, speed8.83; MapTask global46.67 vs43.89, WER14.90 vs14.81, speed9.71. Reject replacement.

13.9 local actual-observation replay, no new model inference. Recording-disjoint speaker assignment model, preserves text/clock, uses native activity and acoustic word anchors. On harmonic126 native-only MapTask 44.44 ->42.22% miss (balanced), AMI52.51 ->50.76% (recall). On harmonic126 TasNet local 47.93 ->46.41% AMI recall (historical pipeline + locally measured selection estimate 5.14x); pairlearn131 AMI local 50.98 ->48.58% recall (10.9x estimated). Nested-calibrated 14.1 model less useful: native AMI51.85%, MapTask unchanged. All are dev replay, not release speed verification. 14.3 actual run uses per-recording fitted CV weights with all copies of target excluded; no model trained on qualification data.

14.2 diagnostic only: combining prior captured acoustic candidates (before 13.6) via reference-only equality classes + exclusive speaker identity mapping, dedup 180ms, AMI 314/459 lexical, 285/459 speaker (37.91% miss even oracle; not strict bound, may consolidate true repeated events); MapTask 150/180 lexical, 140/180 speaker (22.22% miss). This cannot generate a valid transcript and is not automatic accuracy. Need NEW acoustic recovery in crowded AMI, not just selection.

14.3: generalized up to four actual recording-local speaker spectral dictionaries (no third-voice rejection if voice enrolled; independently verify target and competitor). Same bounded original source-clock piece plan, one combined target enhancement + pitch-preserving dilation decode. Pair against normal dilation; then test cheap record-disjoint speaker-label correction and separately direct voice-context embedding. Local three-tone separation/clock/label unit tests passed. Real Windows job pending. No release packaging or stable manifest publication.
