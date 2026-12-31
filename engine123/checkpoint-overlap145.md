# Threadmark automatic overlap 14.5 checkpoint — research only, 2026-12-31

Signed Threadmark 12.0 remains stable. No release, installer, Astropatch, language or approved UI changes. No qualification corpus decoded and no user corrections counted. This checkpoint continues the 25% automatic overlap target; the user's below-50% intermediate milestone was met. Final raw WER <10% and actual desktop multi-speaker queue >=5x gates have NOT been qualified.

## Actual Windows six-case paired development results

All natural mixed-mono recordings, three fixed AMI and three fixed MapTask 120-second clips; 2,504 reference words, 639 overlap words. Pooled raw WER includes insertions; chronological overlap D+S excludes insertions. Timed attribution miss requires both correct lexical content and speaker identity, one-to-one timed match. Research pipeline speed is measured audio seconds / actual elapsed native pipeline seconds, not end-user desktop queue. Hardware varies.

| Run / route | Raw WER | Overlap D+S | Timed overlap speaker miss | Speed | Exclusive correct |
|---|---:|---:|---:|---:|---:|
| 13.6 baseline (52940047374) |18.45|41.47|50.08|8.94x|1617|
| 13.6 0.80 target time dilation |18.21|39.44|45.07|7.02x|1619|
| 14.3 baseline (52941759551) |18.33|40.38|49.77|5.69x|1613|
| 14.3 same-run dilation |18.29|39.44|45.07|4.59x|1615|
| 14.3 dilation + recording-disjoint balanced label correction |18.29|39.44|43.35|4.58x|1617|
| 14.3 dilation + recording-disjoint recall label correction |18.29|39.44|42.88|4.58x|1618|
| 14.3 multi-source suppression + dilation + recall |18.37|39.75|43.35|4.31x|1618|

14.3 actual Windows success job 163909453760. AMD EPYC 7763 allocated 2 physical/4 logical CPUs; no general speed regression inference across runner generations. Multi-source suppression not accepted as default (worse aggregate errors and latency on directly paired comparison). Direct voice-context balanced attribution 49.30% vs 49.77% baseline at 5.37x vs 5.69x; weaker than recording-disjoint label correction. The stronger recall route has 274/639 speaker misses vs 318 baseline, 248 misses occurred with correct target activity and 208 are lexical misses despite correct target activity. Only 26 lack target activity. Thus prioritize recovery of missing/misrecognized speech, not merely speaker detection. All six individual speaker miss rates in 14.3 recall route <50% (35.56,49.47,44.03,25.00,40.54,41.01); this route misses 5x speed, and 25% overall goal and <10% raw WER remain unachieved.

14.2 multi-view reference-only diagnostic (adds 13.6 observed candidate words; 180ms dedup): AMI 339/459 lexical,322/459 correctly attributed (29.85% miss); MapTask 155/180 lexical,144/180 attributed (20.00% miss), combined 466/639 attributed (27.07% miss). Reference-assisted evidence coverage, NOT automatic output, NOT a strict bound; duplicate consolidation can remove true repeats. The next challenge is selecting correct evidence and adding new acoustic recovery cheaply.

## Active experiments to resume

- 14.4 persistent local conditioned decoder, bounded residual gap recheck with actual elapsed budget. Branch verify/threadmark-144-risk-worker commit 4bb0452dfdcdb88f9ea1afc1096bfde1cb632d27, run 52943006824, job 163913629837. Python budget test and syntax pass; Rust/Windows results pending. Measure startup/close, alternate residual suppression, fused lexical/speaker errors; no whole-recording repeat. Proposed automatic path only; no manual review interface.
- 14.5 real synchronized AMI training mixture decomposition preflight, identity alignment, compact learned target mask, distinct official training group validation. Branch verify/threadmark-145-real-training commit 668ffb3759a05eb338232b8dd43dd26d11e95c4a, run 52942929398, job 163913367932. Synthetic mask fitter passed. Real acoustic validation pending. No release promotion from SI-SDR alone; evaluate trained mask only on original real development mixtures if independently accepted. Current train/validation uses reference-exclusive activity to isolate training labels, not production inference. Official public corpus: AMI Meeting Corpus, AMI/AMIDA consortium, CC BY 4.0, https://groups.inf.ed.ac.uk/ami/corpus/ ; scenario partition https://groups.inf.ed.ac.uk/ami/corpus/datasets.shtml . Training cases and validation groups distinct from dev/qualification, no sample audio/transcripts or embeddings retained in branch.
- Recheck run outcomes before rerunning. If real mix linearity fails, report failure; only then consider recombining the synchronized real meeting microphone signals and clearly distinguish that data from original-mix validation. If training passes, test actual ASR on fixed development clips using native turn estimates and guard speaker identity.
- Keep 13.6 fast candidate, plus 14.3 label selection, as separate comparators; combine only on actual paired run. Continue toward automatic <=25% on both chronological overlap D+S and timed speaker miss before independent frozen qualification. Do not publish known-unqualified engine.
