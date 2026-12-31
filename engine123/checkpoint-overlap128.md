# Threadmark automatic overlap research checkpoint — 12.8 (not a release)

Target: <=25% overlap chronological D+S rate AND <=25% timed speaker-attributed miss, automatic only. Then independent frozen corpus, >=5x actual desktop queue, raw WER <10%, no speaker regression, Windows installation and signed update verification. No changes to stable 12.0, other languages or Astropatch. All measurements in this report are fixed mixed-mono development clips, not desktop end-to-end. Never interpret earlier 80% deletion concentration as a comparable overlap miss denominator.

## 12.5 packed target reads, run 52931983246
Both Windows builds passed, both corpus families 3/3 acoustic score rows complete. MapTask job success; AMI job failure only in export of anonymized evidence for ES2011a and ES2009a after scores emitted (AssertionError; likely boundary word, not confirmed in that run). Fixed reference annotation boundary validation in 12.6, all 6 exports subsequently passed. Do not claim all 12.5 checks passed.
Microaggregates (paired same-run baseline, 120s each):
| Corpus | variant | overall WER | overlap D+S | speaker miss | native speed | exclusive attributed |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| AMI | base |21.59%|42.92%|52.51%|8.50x|778|
| AMI | packed-hard |21.37%|41.61%|45.75%|5.79x|780|
| AMI | packed-primed |21.30%|40.31%|45.10%|5.72x|780|
| AMI | direct local |21.59%|40.52%|43.14%|4.68x|782|
| MapTask | base |15.25%|39.44%|44.44%|5.76x|838|
| MapTask | packed-hard |14.99%|37.22%|42.22%|4.37x|838|
| MapTask | packed-primed |14.99%|37.22%|42.22%|4.32x|838|
| MapTask | direct local |15.42%|37.78%|41.67%|4.03x|838|
Packed AMI 34 more correctly attributed overlap words (218->252), MapTask 4 more (100->104). 15/5 added actual lexical observations; insertions rose AMI18->26 and MapTask14->15; overall WER improved. No promotion, slow-runner MapTask fails speed/target. Native direct local no earlier global assignment regression. Direct local not fast enough and MapTask WER regression.
Evidence ceiling (optimistic loose union, not transcript or release score; duplicates across views can inflate): AMI ES2004a available 101/135 lexical, 99/135 timed attributed, miss25.19%/26.67%. MapTask all 3 available lexical151/180, attributed138/180 (16.11% /23.33% miss). Actual strict multi-view replay on ES2004a 34.07% D+S, 36.30% speaker miss, 16.74% WER, conservative cost1.90x. MapTask multi-view no meaningful improvement at 1.27–2.61x. More acoustic recovery needed, not replay everything by default. Raw evidence remains only anonymized CI logs (no raw audio, transcripts, embeddings, personal metadata stored).

## 12.6 harmonic residual, run 52933025709
Both Windows jobs SUCCESS, all 6 paired score rows and evidence, synthetic tone and timing tests pass. AMI baseline8.68x /21.59% /42.92% D+S /52.51% speaker miss. Adaptive standard 6.23x/22.41/43.36/50.11; adaptive harmonic5.75x/22.19/43.14/50.11. TasNet standard5.15x/21.82/42.05/47.93; harmonic4.82x/21.82/42.48/47.93. MapTask baseline5.90x/15.25/39.44/44.44; adaptive harmonic4.35x/15.33/40.00/43.89; TasNet harmonic anchored3.82x/15.33/38.33/42.78. Reject harmonic as default. Optimistic union AMI lexical315/459, attributed282/459 (31.37%/38.56% miss); MapTask lexical145/180, attributed128/180 (19.44%/28.89% miss). Distinct model/signal extraction needed. Actual harmonic identity retained by independent re-verification, no human input. No stable changes.

## 12.7 budget reallocation, run 52933753624
Both jobs SUCCESS, all real rows. Same-run faster hosts; don't compare absolute speed to previous host. MapTask baseline9.29x/14.81%/37.78% D+S/43.89% speaker miss, native20-local9.25x/14.99/37.78/43.33. Lower native .08 + packed .22 utterance8.45x/15.07/41.67/57.78; .12+.16 utterance8.38x/14.73/38.89/51.11. AMI base10.35x/21.59/42.92/52.51, native20-local10.29x/21.52/42.70/52.51. .08+.22 utterance7.81x/21.89/42.92/52.72; .12+.16 utterance7.79x/22.11/43.36/53.59. Reject removing native conditioned budget: attribution regresses despite speed. Very light overlap skip works, but does not solve hard corpus. Keep .20 baseline and targeting research only.

## Next distinct acoustic model
Run 52934621805, verify/threadmark-128-ps4, commit 816b07a8eed7ae894d1e3cf5127402c5d047668f. ONLY MapTask-q3ec4 and q4nc4, no AMI because the public PS4 checkpoint trained on AMI among other real meeting corpora. Pin https://huggingface.co/TaurenMountain/PS4/tree/8feb7a1b3da1264659f155c42bfb40a5be88d730, SHA256 3d5621c89e4af7d6a42180604aa191962636826b244c86cc3ac5bc2508064196; official Apache-2.0 model card, full dependent dataset/speaker model license + training-split review needed before redistribution. Script imports audited, weights_only PyTorch CPU load, independent actual same-recording 3s exclusive voice enrollment, target-conditioned separation, independent speaker embedding verification, no reference to choose targets, 25% selected source input cap; compare actual native+extraction+ASR+fusion time. 45s accumulated separator limit, no whole-recording pass. Do not claim any gain until actual CI results. No user audio or remote inference, no model shipping.
Sources: https://arxiv.org/abs/2607.08111 ; https://github.com/TaurenMountain/PS4 ; https://huggingface.co/TaurenMountain/PS4/blob/main/README.md ; https://github.com/REAL-TSE/REAL-TSE-Challenge
Local executor disconnected during 12.7 implementation; GitHub research workflow successfully built/tested and measured independent of local executor. Goal remains active. If PS4 contributes real lexical recovery, assess CPU speed and model portability, training exposure, and carefully consider dedicated local target extraction vs optional targeted overlap review. Do not use manual confirmation toward automatic metric.
