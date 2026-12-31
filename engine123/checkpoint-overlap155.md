# Threadmark 15.5 checkpoint — 31 December 2026

Prior checkpoint: verify/threadmark-153-checkpoint 31ea7e4a750d39d65ed8b0d2997f3a8eb85531aa. Goal stays active: automatic chronological overlap reference D+S and timed attributed miss <=25%, no human correction counted. Frozen separate qualification corpus untouched, final actual desktop queue >=5x raw WER<10% and speaker nonregression unqualified. Stable signed 12.0, Astropatch, UI and other languages untouched; research only, no installer/release publication.

## New actual live benchmark — 15.0
Run 52945343475, job 163921422341, successful. Same six real 120s mixed-mono development clips, 639 overlap / 2504 total words. Actual native research throughput, not desktop queue.
| Variant | Raw WER | Chronological overlap D+S | Timed overlap speaker miss | Speed | Exclusive matched attributed |
|---|---:|---:|---:|---:|---:|
| Baseline |18.45|41.47|50.08|8.54x|1617|
| Expanded adaptive target dilation |18.05|38.65|43.82|6.49x|1619|
| + recording-disjoint speaker model |18.05|38.65|41.78|6.48x|1622|
| **+ sequence + speaker models** |18.01|37.40|40.06|6.48x|1623|
| + native blank-probe margin 2 + sequence/speaker |18.01|37.40|40.06|6.49x|1623|
| + native blank-probe margin 4 + sequence/speaker |18.01|37.40|40.06|6.49x|1623|

All six clip-level attributed miss rates under 50% (31.11,49.47,41.04,25.00,32.43,37.41). Actual clip speeds 5.88,6.11,6.02,7.80,7.10,6.36x. 40.06% = 256/639 misses, 37.40% = 239/639 overlap D+S, 18.01% = 451/2504 raw edits. No exclusive attributed regression (+6 matches relative baseline), but raw WER still far above 10% on difficult corpus. Native blank probing compiled/ran with 16 and 40 changed blank jumps respectively, no pooled gain whatsoever; reject as default, keep unmodified decoder. Use original packed_worker144 for next experiments. Numeric selection models fit with all copies of target recording excluded, not release qualification. Strongest actual candidate: unmodified greedy adaptive expanded + sequence + speaker.

Reference-assisted observed union (prior checkpoint) covers 480/639 attributed overlap events (24.88% miss) and 506/639 lexical (20.81%) across many runs. This is multi-pass reference-scored evidence availability, NOT automatic accuracy, not single-pipeline cost, not strict bound. Continue new actual acoustic recovery rather than claiming 25% achieved.

## Real headset training
15.3 successfully fit using original mixed-mono and synchronized segmented individual-headset public audio. Run 52946106591 job 163923976446. 192k sampled training / 96k validation TF cells, 8 training and 4 validation target channels, sessions ES2002a, ES2005a, ES2007a distinct from ES2006a and ES2008b. ES2012a/ES2013a unavailable. Mask MSE 0.17606 -> 0.11307 (35.8% improvement), but mean validated waveform SI-SDR gain only +0.015dB, two of four improve, rejected. No weights exported.
15.4 phase-sensitive energy-weighted complex-mask objective and hyperparameters selected only on one internal training meeting. Run 52946645798 job 163925767964 success. Internal chosen epoch 4, blend .75, internal gain +.152dB. Actual distinct validation mean -0.080dB, 2/4 improve, rejected. No model weights exported. Stop repeating this shallow mask objective on same small teacher set; if pursuing learned separation, require larger/disparate training corpus or stronger model. Only official training-group data, not frozen qualification. Source: AMI Meeting Corpus CC BY4.0 https://groups.inf.ed.ac.uk/ami/corpus/datasets.shtml and official EdinburghCSTR segmented dataset https://huggingface.co/datasets/edinburghcstr/ami. Same-room acoustic diversity and source model pretraining exposure uncertain.

## Active next experiment
15.5 compact-risk target planning: branch verify/threadmark-155-context-risk 1adf1e153b777d4eaf610e3388e1921b32ca92ca, run 52947311286. Compare paired expanded strongest 15.0 baseline vs variable context and actual initial draft/conditioned disagreement in genuinely processed cores. Short interruption context .68s, medium .48, long .32; target candidate budget .40, virtual cap .44; original defaults unchanged. Both actual audio paths one packed read and same disjoint sequence/speaker models. No native blank probe. Test code and Windows run pending; executor offline but connector and runners work. Do not rerun until result collected. Next consider integrating strictly budgeted residual reread into best route or genuine selective decoder N-best only if actual model logits support it, and evaluate paired six-case. Preserve performance/false insertion and speaker evidence gates; no desktop release.
