# TeCo and ZuCo sentiment averaging

Open the pinned Colab notebook on CPU. Mount the Drive that holds the saved
`trial_archive_125hz`, `classification_similarity`, and TeCo task 2/3 caches.
Run **Prepare inputs** once. Set **Experiment** to E1 and run the experiment
cell. Repeat a time-limited batch until it says the selected shard is finished.
Then select E2, E3, E4 or E5. The report cell refreshes Excel, CSVs and figures
from the completed checkpoints.

| Experiment | What runs | Additional data |
| --- | --- | --- |
| E1 | Full Task 1 and SR references. Thirty TeCo-sized ZuCo draws for each matching method. Ten seeds, three targets, four split types. | The saved EEG and frozen labels. |
| E2 | Train on 1 or 5 trials per vector. Average linear decision scores over 200 test regroupings per K for the same E1 cohorts. | The same cache. E2 stores the per-trial scores in compressed checkpoints. |
| E3 | TeCo data, label, regularization, region, feature and averaging variants. After the TeCo runs, enable **ZuCo follow-up** to test up to three qualifying settings per target on SR. | Pooled variants need saved TeCo 2/3 and reviewed labels. Exact windows need the saved 125 Hz epochs, read by the **Prepare exact windows** cell. All-fixation runs need native TeCo Task 1 pickles. |
| E4 | 100 label permutations within reader for Task 1 and the first trial-matched SR polarity draw. Test the same K grid. | The same cache. |
| E5 | Per-reader polarity BA and macro-F1 with the E2 single-trial training setup. It uses any saved E2 decisions for the two full baselines. | The same cache. |

The default batch stops starting new seeds after 25 minutes. One seed in
progress may finish after that. Preparation and reporting have separate runtimes.
The full sweep can take multiple batches. Use distinct shard indices if running
in parallel and finish preparation first. Run only one writer for a given
experiment, shard and setup. CPU times depend on Drive I/O, class support and
cohort size.

Outputs are in `My Drive/Thesis/Results/word_sentiment_eeg/sentiment_averaging_experiments_v1/`.
Look for `E1_long.csv.gz` through `E5_long.csv.gz`,
`Sentiment_Averaging_Experiments_v1.xlsx` and the target PNGs. Keep the
`fits` and `inputs` folders to resume. The linear decision checkpoints can
consume several GB over the complete E2 grid.

## What to compare

- The baseline uses verified historical EEG features from before the gaze correction.
  Train and test partitions are made before averaging. Averaging uses the known class
  within each group. The tests measure separability of labeled averages.
- Exact K discards remainders. Max-K keeps them. In the same-occurrence variant
  an exact group must fit within the readers who saw that occurrence in the
  evaluated partition. Its effective ceiling is 12.
- The trial-matched draw matches each paired TeCo reader's observed class counts.
  The occurrence-matched draw uses TeCo's observed distinct occurrence counts
  per class and retains every selected ZuCo trial. The report lists the realized
  seed and draw counts. Shrink percentiles use draws with all ten matched seeds
  containing complete results at K 5, 10 and 20.
- Three-fold seed scores pool confusion counts across folds. The number of evaluated
  samples is summed across the folds. In E2 and E5 it is also averaged across
  regroupings. Partial folds and exact-K support failures remain visible in the
  long CSV. The plotted bands show draw spread and shuffled-label spread.
- TeCo Tasks 2/3 use their revised lexical/contextual agreement labels. The wider
  variant uses contextual labels regardless of lexical agreement. The sentence-level
  variant uses original sentence ratings on content words. It measures sentence
  polarity from fixation EEG. The residualized variant uses log frequency counted
  once per normalized spelling at each source occurrence. If a word property
  cannot be recovered, the residualized models use the training-group median
  in that fold. A property absent from the entire training fold makes the
  residualized EEG fit unavailable. Other model variants keep those trials.
- The all-fixation variant keeps the original eligible first-fixation cohort and
  adds each distinct, valid later fixation it can recover for those occurrences.
  A reader's fixations of one occurrence share a fold assignment. The temporal
  overlap purge is reapplied after expanding the cohort.
- The exploratory ZuCo follow-up ranks the TeCo improvement over its own baseline
  at K 5, 10 and 20 across the four split types. It requires positive average
  improvement and at least 60 matched cells out of 120 possible per target.
- The exact-window cache uses native electrodes at 125 Hz with inclusive
  endpoints. The 300–500 ms variant uses the two saved regional bins and the
  original left-inclusive, right-exclusive convention.
