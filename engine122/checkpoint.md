# Threadmark 12.2 research checkpoint — goal ACTIVE
Stable signed Threadmark 12.0 remains unchanged; no new release. No Astropatch,
UI, user data, or language changes. Local executor disconnected; independent
Windows Actions tests continued. No held-out qualification inference yet.
Target remains >=5.0x end-to-end and <10% chronological corpus WER with speaker
accuracy, no hidden omissions, and signed-release gates. See engine121/holdout.json.

## Measured results
- Run 52907956207, native word-time conditioned INT8 research, three two-speaker
  MapTask dev clips 360s/1161 reference tokens. Same runner released 12.0 full
  pipeline 3.168x, WER17.23%, cpWER51.34%, correct timed speaker matches771/970.
  Candidate 20s, min speech .08s native isolated cold pipeline 7.547x,
  raw chronological WER19.38%, cpWER13.44%, correct timed speaker matches975/984.
  Individual raw WER14.23%,19.21%,21.45%; cannot market target. 20s/.5s
  7.655x same WER but cpWER13.61%, correct974/984. 12s/.08 7.677x WER19.81%;
  30s/.08 7.323x WER20.16%. Candidate scope includes native PCM, startup,
  recognition, diarization; no actual desktop queue. AMI counterpart all
  variants returned incomplete/empty/error; not a candidate pass.
- Run 52907711177 MapTask compact unconditioned recognition-only 35–39x,
  8.37–19.52% WER. AMI job returned zero recognized words, 100% WER.
  Run 52908681245 hybrid both AMI and MapTask returned empty draft and hybrid,
  100% WER; reject despite nominal 5–7x duration. Need fail-closed selection.
- Fixed AMI human segment annotation fields transcriber_start/transcriber_end.
  Calibration run 52910958231 passed exact interval speaker error tests:
  3 AMI human-annotated 4-person dev clips, 459.452 reference speaker-seconds.
  Default aggregate DER32.00%, overlap recall38.68%, precision98.73%.
  Edge-pad (.45/.40, .08s both ends) DER26.29%, overlap recall52.72%,
  precision92.02%, covered 1205/1268 timed word units vs1159. On two-person
  MapTask activity *proxy* (not standard DER), default9.86% vs edge-pad21.04%.
  No global aggressive threshold. Sensitive & hysteresis comparisons recorded.
- Adaptive native threshold run 52911770915, count-gated edge (>=3 predicted
  labels), identical default output on all 2-person MapTask; AMI original
  DER32.00→26.29, overlap recall38.68→52.72. Additional fixed dev AMI ES2002a
  and ES2006a aggregate DER42.80→39.74, overlap recall15.76→17.62%, precision
  100→97.75%. ES2005a fixed window failed preflight too little speech or
  insufficient speakers, explicitly retained as failed fixture. New dev
  clips are NOT holdout. Gated strategy promising but far from perfect;
  evaluate actual recognition WER, speaker attribution and speed before use.
  Overlap-only expansions less effective; preserve default two-speaker path.
- Independent acoustic retiming and three-view bounded verification pure
  tests PASS (52911770915 all three jobs before corpus). Retiming never alters
  words/speaker IDs; only actual observed timing pairs, repeated anchor veto.
  Verification: primary conditioned + related compact draft + separate
  Zipformer architecture, exact same candidate phrase corroborated by
  bounding and internal native onsets; 15% max actual audio budget including
  context. Exclusive speech only; overlapping/interrupted speech veto.
  No pure deletion, shorter rewrite or fabricated times; retain original
  alternatives. No claimed empirical correction gain yet.
- Native compact portable probe 52911894191, two exact paired audio hashes
  on Intel Xeon 6973P-C and 8573C, 2 logical-thread configuration. Native
  recognition output digest identical across both runners for each of 3
  optimizer variants. Level3 AMI ES2004a 17.37% WER, 423 words; MapTask q2nc1
  8.37%, 237. Level1 16.95% and 7.95%, but slightly slower. Recognition only,
  17.78–25.26x across runners/configs. Earlier empty-output root cause not
  proven; thread count now being isolated. Do not infer all CPUs supported.
- First batch timing tests 52910014464 and 52910958251 failed standalone
  unit import (embedded Windows Python ignores PYTHONPATH). Corrected explicit
  sys.path and system Python unit test. Both actual tests pending below.
- First optimizer probe 52911205357 failed scipy missing. Retry passed.

## Active runs (check these before repeating)
1. 52912004225, commit 5f3a861d0320074993149cb34cf906e30eb128d7, same native batch1/joint4,
   batch2/joint1, batch4/joint1, full conditioned+draft+diarizer, actual cold
   speed/native timestamps plus conservative Zipformer verification on batch1.
   RECON122, jobs AMI163811438231, MapTask163811438397.
2. 52912433522, commit 0a5e8ef01414910662fe4ec6e139aca77cac8430, isolated thread count 1/2/4
   and repeated 4-thread configurations for both exact audio hashes,
   ORT122, job probe 1=163812872488 and 2=163812872320. Compare same runner
   and transcript digests, never accept empty output as success.
3. 52912650405, commit 54c5baa0f29a2750aa0468f3a6278b9c0905ad34, parallel 2-thread draft + 2-thread
   raw diarizer prefills vs serial and count-gated adaptive strategy. Cold
   full conditioned + time consensus + bounded verification on adaptive.
   LANE122. Compare with same-runner 12.0, individual failures. This research
   may fail compilation or runtime; validate, no release claim.
All source/metric code is isolated research; user installer untouched.
## Next
- Read active runs and compact numeric metrics. If batch joint settings fail,
  isolate; if portability thread count causes silence, use reproducible
  configuration and explicit nonempty speech guard/fallback. Evaluate
  Level1 actual WER on entire corpus and selective alternative recognition.
- Optimize conditioned pipeline: batch only when measured viable, cache
  identical PCM features if exact native output preserved. Improve primary
  WER especially high-overlap, use actual overlap recovery/verification and
  do not claim cpWER as chronological WER.
- No holdout tuning. Need real desktop queue integration and long recording,
  paired same hardware repeated holdout, individual sample failures and
  diarization/word-level attribution. Native model licenses and backend
  portability, optional provisioning and graceful fallback must pass.
  Existing signed 12.0 remains stable until all Windows gates pass.
