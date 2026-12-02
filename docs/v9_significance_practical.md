# Practical v9 significance testing: three CPU parts

Run the three `v9_significance_part1/2/3.ipynb` notebooks on **CPU**, one per account.
All three accounts must have edit access to the same shared Thesis folder, exposed
as `MyDrive/Thesis` (a shortcut works). No source data need copying.
Stop the old notebook first; keep all its files.

## What changed and why

The old 999-shuffle job repeated a full input/model search even around statistics
from a preset model. The new preset path fits only the original preset classifier
in the original three outer folds. It retains the original grouping seeds, class
coverage checks, preprocessing, overlap purge and label-dependent averaging.
Original balanced accuracy **and evaluated-sample count** must reproduce within
1e-8; otherwise the result stays untested. Macro-F1 is still descriptive.

Use **199 shuffles**, fixed in advance. Minimum Monte Carlo p is .005; completed
p = (exceedances + 1) / 200. Show an exact 95% binomial interval for the underlying
null-tail probability and flag intervals containing .05. This is Monte Carlo
uncertainty, not an effect-size confidence interval. No interim small p is final.
Stop a weak test early only after its lowest possible final p exceeds .05; report
a bound, not an invented exact p. Failed null fits count as +infinity.

The smaller number of shuffles sacrifices p-value precision. Raw p < .05 remains
exploratory on previously examined data; borderline results need more shuffles or
independent confirmation before a firm claim. Changing this precision does not
change any historical accuracy/F1 score.

## Scope of selected-model tests

Full reselection is retained for one averaged primary condition per main target:

| Target | Primary holdout |
|---|---|
| Reader identity | Unseen sentences |
| Identity of five/ten frequent words | Unseen sentences |
| Fixation duration, threshold 200 ms | Unseen readers |
| Positive/negative, neutral/nonneutral, three-class sentiment | Unseen readers, complementary sentiment workflow |
| POS, content/function, semantic nouns, ZuCo reading task | Unseen readers |
| Spatial selected region; broader sentiment sweep | Unseen readers |

Choose exact40, then Max40, then 10 **by historical availability only**; never use
the observed accuracy to choose. Full input/model search repeats inside every
null. Other selected-model conditions remain descriptive. The 150/250 ms duration
alternatives keep preset tests. Numeric tests use Ridge alpha=1 and its pre-onset
control; other numeric regressors remain descriptive. All available preset EEG,
pre-onset, paired-fixation and corrected occurrence-level controls remain in scope.
The complete original hypothesis inventory is retained in the merged result.

The reader/recording/sentence exchangeability assumptions and their limitations
are inherited from the original protocol, not relaxed to independent row shuffles.
Known labels construct averages. Reader identity can reflect recording/session;
reading task is confounded with text/session. Association is not a causal or
sentiment-specific effect. See `v9_significance.md` for the original null schemes.

## Parallel work, resuming and merging

The plan deterministically assigns whole conditions to three workers with rough
cost balancing. Outputs are separate:

```
Results/word_sentiment_eeg/v9_significance_practical/
  part1/  part2/  part3/  merged/
```

Each worker saves atomic checksummed state after each new null draw, including
observed values, exact completed slots and conservative failures. Reopening the
same part resumes that state. A completed part verifies checksums and does no
new fits. A five-hour session checkpoint is not necessarily full completion.
Progress reports condition x/y, shuffle x/199, and an upper timing estimate for
the current condition if every remaining draw is needed. No reliable whole-run
ETA is inferred from a single easy or difficult condition.

After all parts finish, rerun **only the last cell of Part 1**. The merge verifies
completion, file checksums, identical code/environment/plan, consistent sources,
exact worker membership and no missing/duplicate tests. It calculates BH-FDR and
Holm over the original global families, with untested rows assigned p=1. No
per-shard correction or final workbook markers before this merge.

At most 14 MB per worker plus 5 MB merged output: **47 MB** combined. Inputs and
old outputs stay read-only. Compatible old draws require the original protocol,
scientific versions, code/core hashes, event/label/feature signature and key list.
Finite preset statistics have identical outer fits; an old unused-inner failure
(+infinity) is conservatively retained. Missing/incompatible draws are computed
anew. No files are deleted and no features or EEG are copied/extracted.

## Validation and timing evidence

Cloud tests compare original and fast preset scores/counts with original and
shuffled labels, verify that selected models are reselected, exercise actual
worker interruption/resume/completion, validate global merge and corrupted-part
rejection, and check Monte Carlo threshold flags. Original adapters and real
cached-file loader tests still run separately.

On a GitHub-hosted CPU with two BLAS threads, synthetic 21,216-row TeCo-shaped
inputs took about 0.3–2 seconds for a three-fold preset EEG/pre-control shuffle,
and 4–5 seconds for a three-fold selected-model shuffle with exact40 averages.
These are timing references, not a real-data duration guarantee. Real convergence,
ZuCo cohort size and Drive latency matter. Budget hours per part, not days; if a
part reaches its five-hour session limit, rerun that same part to continue.
