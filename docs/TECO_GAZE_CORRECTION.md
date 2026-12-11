# Continuous gaze regression for TeCo

Run the CPU Colab notebook on the Drive containing the original TeCo task
pickles, revised task 2/3 labels, ZuCo SR recordings and historical ZuCo map
reference. High RAM is useful for the largest native TeCo pickles. The program
stages one native recording at a time on the runtime disk and saves compact
per-recording checkpoints on Drive. No corrected raw pickle is written.

## Correction and verification

- Pair the stored EEG and eye-tracking fixation slots. Match each EEG segment to
  continuous EEG with the existing full-segment matcher. Estimate a sentence
  clock offset from the median of the validated fixation anchors. Require at
  least three compatible anchors, and report the inlier count and alignment error.
- Linearly interpolate gaze between measured samples within the sentence. Fit
  x/y slopes independently for every native EEG channel of each reader.
  Centering within sentence gives each sentence its own intercept. The final
  slopes use all alignable reading sentences from the requested tasks.
- Subtract only the centered gaze term, then average-reference and low-pass at
  40 Hz. Baseline each full gaze-covered first-fixation epoch at −200 to 0 ms and
  apply the existing 100 µV rule. Before/after plots compare identical epochs.
- For verification, group repeated sentence text into the same fold. Check
  residual gaze coupling and matched left/right FRPs using coefficients fitted
  without that fold. Use measured gaze timestamps for the coupling diagnostic.
  Look at the reader-level range and the saved alignment coverage as well as the
  median. An alignable sentence can have a nonzero residual association.
- Audit the released ZuCo SR EEG with the same alignment and correlation
  procedure, with frontal left/right sites chosen on the native montage. Apply
  no gaze regression to ZuCo. Missing alignments give missing statistics.
  Small horizontal-gaze correlations cannot rule out other ocular artifacts.

## Figures

Task 1 maps keep the original word-class rules. Task 2/3 maps use the revised
Persian labels with lexical/contextual agreement and report exact token joins.
The gallery keeps the old regional, GFP, reader and group layouts. The shared
224–304 ms and strongest-window scalp maps mark electrode tests. The window
scan uses exact reader sign flips and max-|t| across electrodes and windows.

The cross-dataset displays compare new gaze-corrected TeCo task 1 (40 Hz) with
the verified historical ZuCo SR map reference (30 Hz). Use the normalized
contrast maps for spatial shape and the separate dataset scales for native
voltages. The pooled voltage and TeCo-minus-ZuCo maps are descriptive because
native scales and preprocessing can differ. Regression can also remove neural
activity associated with gaze. No classifier, RSA, or VAE is run.

The final figure folder and regenerated filenames use the `_gazecorrected`
suffix on the figures and tables. Drive results are independent of the original
map/FRP runs. Checkpoints can be reused by rerunning the notebook.
