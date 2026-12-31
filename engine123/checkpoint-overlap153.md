# Threadmark 15.3 automatic overlap research checkpoint — 2026-12-31

Continue the user's target automatic overlap lexical D+S and timed speaker miss <=25%, no user corrections. Stable signed 12.0, Astropatch, UI and non-English untouched. No independent frozen qualification predictions, Windows install or update publication. Final gates actual desktop queue >=5x, raw corpus WER <10% and speaker nonregression remain unqualified.

## Actual live paired Windows development experiments
Six natural 120s mixed-mono clips, AMI + MapTask, 2504 reference words and 639 overlapping. Pooled chronological D+S excludes insertions; raw WER includes insertions. Timed attributed miss requires both matched word/clock and identity from exclusive speech. Speed is actual native research pipeline, not desktop queue. Runner hardware differs; compare within-run.

| Run / route | WER | Overlap D+S | Timed speaker miss | Research pipeline | Exclusive correct |
|---|---:|---:|---:|---:|---:|
| 14.3 previous best accuracy |18.29|39.44|42.88|4.58x|1618|
| 14.4 baseline |18.45|41.47|50.08|9.10x|1617|
| 14.4 dilated persistent worker |18.21|39.44|45.07|7.14x|1619|
| 14.4 bounded second residual |18.25|39.12|43.97|6.36x|1619|
| 14.4 residual + label |18.25|39.12|42.25|6.35x|1622|
| 14.8 baseline |18.45|41.47|50.08|7.74x|1617|
| 14.8 uniform target dilation |18.21|39.44|45.07|6.10x|1619|
| 14.8 uniform + label |18.21|39.44|43.04|6.09x|1622|
| 14.8 selective target-only, equal source cores |18.13|38.97|44.44|6.16x|1619|
| 14.8 target-only + label |18.13|38.97|42.10|6.15x|1622|
| 14.8 expanded core coverage |18.05|38.65|43.82|6.04x|1619|
| **14.8 expanded + label** |18.05|38.65|41.78|6.03x|1622|

14.4 success run 52943006824 job 163913629837: persistent native model, six bounded residual rereads all executed without fallback. Budget cap 16%, decoded residual 6.40–19.2s/120s. 14.8 success run 52944128662 job 163917403886: AMD EPYC 9V74 2 physical/4 logical cores. All six clip speeds 5.49–7.36x in expanded+label. Individual speaker miss 33.33,50.53,43.28,25.00,35.14,38.85. One hard AMI clip remains >50%. Best measured actual aggregate candidate, no final qualification. Exact source maps preserve original timestamps; only overlap-adjacent portions dilation (0.70 short/.80 long) and clear context unchanged. Expanded target budget .36, final virtual decode cap .44.

## Captured actual-observation replay (not live throughput)
14.7 sequence ranker numeric features: monotone within-speaker exact lexical anchors, local acoustic sequence adjacency and bounded same-voice timestamp collisions. Train each fold excluding ALL copies of that recording; no reference features/token IDs or generated words. Test on captured six real views. Individual sequence-only WER slightly worse; combined label-only/sequence replay better on recent 14.8 and 14.4 observations:
- 14.8 expanded + label-only reproduced 18.05 WER / 38.65 D+S / 41.78 speaker miss.
- **14.8 expanded + sequence-recall + label: 18.01 WER / 37.40 D+S / 40.06 speaker miss, estimated 5.96x**, exclusive correct 1623, 21 new actual-observed words. Timed historical capture plus timed local selection; not same-run production throughput.
- 14.8 target-only + sequence-recall + label: 18.01 / 37.72 / 40.38, 6.07x estimate.
- 14.4 residual + sequence-recall + label: 18.21 /38.18 /41.16, 6.28x estimated.
- 13.6 dilation + sequence-recall + label: 18.25 /38.65 /41.94, estimated 7.0x.
- 14.3 dilation + sequence-recall + label: 18.33 /38.97 /41.63, estimated 4.58x.
15.0 contains fold-specific CV coefficients and tests real combined strongest expanded route. Keep experimental, compare insertion/total WER and speed.

## Score-only evidence coverage
Union of actual acoustic observations captured from packed125, harmonic126, pairlearn131, precondition134, dilation136, multisource143, risk144, adaptive148 (plus singlepass138 if available), linking reference equality solely to score, clustering at 180ms:
- AMI: 350/459 lexical (23.75% miss), 334/459 speaker (27.23% miss).
- MapTask: 156/180 lexical (13.33% miss),146/180 speaker (18.89% miss).
- combined 506/639 lexical (20.81% miss), 480/639 attributed (24.88% miss).
This is reference-assisted multi-pass evidence coverage, NOT automatic transcript accuracy or a strict theoretical bound; cluster consolidation may suppress actual repeats and multiple passes do not meet single-pipeline cost. Evidence availability is encouraging; automatic selection still must reach goal.

## Pending experiments and data transport
- 15.0 native blank probing, branch verify/threadmark-150-native-blank-probe 0d805724bf2feeddc122cb84c437a747ca08e08b, run 52945343475, job 163921422341. Exact Cargo pin build-local crate patch passed Python anchor unit tests and Windows compilation/test step. No third-party source committed. While target and competitor active (or within impending skipped frames), revisit uncertain predicted blank skips without changing original winning token or re-encoding; <=10% of active frames / max 12 changes per pack. Paired same strongest 14.8 expanded clocks, probe margins 2/4, labels and sequence. Actual benchmark in progress.
- 14.5/14.6/14.9 real teacher transport: official full headset host 503, alternate mix-only HF mirror 404 for headset, fixed windows corrected but most channels unavailable. 14.5 IS1001a and 14.6 ES2002a verified actual mixture linearity; no complete real training fit. Stop retrying failing host. 15.1 alternate official EdinburghCSTR AMI segmented source via Hugging Face dataset viewer worked exactly for ES2002a, ES2005a, ES2006a; other three training/validation groups returned zero rows. 15.2 replaced only transport-invalid cases before any fitting. Three training groups verified, ES2008a alignment failed and ES2010a unavailable, one validation group only; no fit. 15.3 branch verify/threadmark-153-segmented-teacher 5904177ef73e333ab761195f50d5319de0c7268c, run 52946106591; training three successful groups ES2002a, ES2005a, ES2007a; validation ES2006a, ES2008b (whole ES2008 group excluded from training, earlier a had no verified data/no training fit), ES2012a, ES2013a (use all valid). Bounded 8 sample shift (0.5ms) fitted from alternate exclusive time blocks with distinct heldout gain/correlation check. Unit positive 3-sample correction passed locally; reconstituted source from checkpoint after executor offline, CI runs test. Require >=3 train, >=2 validation groups, >=6/4 targets, >=0.5dB SI-SDR benefit on >=75% heldout target channels; then actual ASR test needed. Same-site AMI training diversity limited. Sources: AMI Meeting Corpus CC BY4.0, official scenario training groups https://groups.inf.ed.ac.uk/ami/corpus/datasets.shtml, official segmented dataset https://huggingface.co/datasets/edinburghcstr/ami. No raw audio, transcript or source identity exported.
- Local executor disconnected (offline); GitHub connector remains functional. Continue independent runs, do not repeat pending jobs. No release promotion. Next if 15.0 successful compare paired metrics, then adapt residual budget to 14.8/15.0 strongest route. If 15.3 acoustic mask accepted, implement reference-free inference from native activity and recording-local dictionaries with voice verification and direct paired ASR.
