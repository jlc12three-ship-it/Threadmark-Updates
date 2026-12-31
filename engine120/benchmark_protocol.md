# Threadmark English multi-speaker target: 5x RT, WER below 10%

11.9 remains the released baseline. 12.0 is a research label, not a released version.

## Development fixtures
Fixed reference annotations and original mono AMI mixed-headset tracks. Use the
previous balanced two-minute excerpts from ES2004a, ES2011a, ES2009a and the
dominant-speaker excerpt from ES2004a. These may map mechanisms, not qualify
the final marketing claim because they were seen during development.

## Qualification
- Freeze candidate, thresholds, model revision and fixture IDs before testing.
- Separate real meeting recordings from any tuning clips. Include at least four
  different meetings, a mix of interruptions, turn-taking and simultaneous
  speech; fixed time windows selected without viewing candidate predictions.
- Measure cold (installed model present, no output/checkpoint) wall time from
  worker invocation through final attribution and report; verify real recording
  queue end-to-end separately. Exclude one-time model download explicitly.
- Corpus speed = sum(audio duration) / sum(wall time), not arithmetic mean of
  per-clip rates. Report every clip and do not hide underperformers.
- Corpus WER = total substitutions + insertions + deletions / total human
  reference words. Use the same normalization for each model, no removal of
  fillers or overlapped words. Report errors by overlap and non-overlap.
- Track matched-reference-word speaker attribution, count matched words,
  unclear labels, and unresolved overlap regions. Do not turn unknown labels
  into confident names to improve apparent attribution.
- Repeat measurements on the same hardware; disclose CPU/GPU, resource
  budget, duration, reference dataset and model/backend scope. Verify long
  real recordings and real queue, not merely decoder/kernel speed.
- Release only improvements that do not regress other English modes or foreign
  language behavior, retain recordings and checkpoints safely, and meet
  signed update and Windows recovery gates.
- A 5x / sub-10% claim is benchmark-scoped, not a universal promise.
