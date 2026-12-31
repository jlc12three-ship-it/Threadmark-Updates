# Threadmark overlap checkpoint 16.5 (research only)

Stable signed Threadmark 12.0 and Astropatch unchanged. No independent qualification, desktop queue, installer or update test in these research runs.

## Actual 15.9.1 joint CTC
GitHub Actions 52952857963 / job 163946516395, success. Pinned joint model, hash verified, real mixed mono six development clips, 720s, 2504 words and 639 overlap words.
- Native: 318/639 attributed misses (49.77%), 258/639 chronological D+S (40.38%), 459/2504 WER 18.33%, 30 insertions, exclusive speaker correct 1613, 5.63x.
- Expanded binary control: 256/639 (40.06%), 239/639 (37.40%), 450 edits (17.97%), 41 insertions, exclusive 1619, 4.47x.
- Joint only: 278/639 (43.51%), 244/639 (38.18%), 453 edits (18.09%), 38 insertions, exclusive 1619, 4.54x.
- Joint residual: **248/639 (38.81%)**, 233/639 (36.46%), 445 edits (17.77%), 41 insertions, exclusive 1619, **3.76x** (min 3.35x). Eight extra attributed words against paired expanded control, no per-clip attributed regressions. Joint input 58.88 source seconds across six clips; joint decode+process 29.88s.
- Compare with repeatable 15.8/16.0 posterior: 250/639 (39.12%), 235/639 (36.78%), 447 edits (17.85%), 4.43–4.53x on slower Windows host. Slightly better raw accuracy but cost makes joint residual unsuitable as Rapid default. The joint model trained partly on AMI, so these are development, not held-out qualification.
- Joint source branch 4b2e5167bb8e8a3937f58f8cf4f8e62563398b5b.

## Active tests
- 16.3 confidence native exact greedy logit/word grouping instrumentation, no decoder changes. Local synthetic calibration and exact source patch anchors pass. Paired Windows branch 0379900d96ce106a44060d84bfc4ebb59990ace6, run 52954551328, job 163952145644, running. Actual confidence alignment, WER and speed not yet verified. Disjoint residual logistic calibration observes only genuine decoder outputs.
- 16.4 targeted joint residual after frozen posterior recovery, planner tests pass. Branch 782f619c2600789abdc5fe01dd74c2bdb12e8502, run 52954870406, job 163953212408, running. 25% speaker-duration budget, no reference in planning, speaker reassignment only on new joint acoustic evidence. Not yet measured.
- 16.5 exact monotone weighted chain optimization (clock-bisect + Fenwick). Synthetic randomized and tied-clock cases pass; real captured dev evidence replay of 42 views and 184 actions, exact actions/features, 0.246s -> 0.239s (1.03x short selection). Synthetic 2k words 0.575s -> .029s (19.53x helper); 24k words .324s optimized. Not end-to-end transcription speed or production-qualified. No raw evidence uploaded.

## Next
Collect running results; maintain exact paired controls. Continue automatic engine toward <=25% overlap D+S and speaker miss, no user corrections counted. Independent frozen corpus and Windows desktop queue >=5x/raw WER <10% plus speaker nonregression remain final gates. No stable publish until Windows install/signed update verified. Other languages and UI unchanged. 
