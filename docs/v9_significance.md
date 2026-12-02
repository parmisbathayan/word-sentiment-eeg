# Statistical testing for the v9 experiment review

Run `notebooks/v9_significance.ipynb` in Colab on CPU. Use the same Zyion Drive
account as the original experiments. Existing scores and input files are read-only.
The notebook reuses saved metadata, labels and compact features, including existing
advanced binary inputs and confirmed first/second-fixation features. It never
re-extracts EEG, invokes an annotation model, or regenerates a missing cache.

## Scope and decisions

- Include the original initial/spatial/broader TeCo sentiment experiments,
  `teco_other_targets`, the unseen-reader sentiment follow-up, linguistic targets,
  corrected independent occurrence controls, same-word confirmed fixation pairs,
  and numeric EEG predictions. TeCo uses task 1; ZuCo uses the original SR noun
  selection or SR/NR/TSR task selection, as appropriate.
- Exclude the superseded duplicated-reader non-EEG scores and old cross-sentence
  repetition. Dummy scores and counts are reference quantities, not hypotheses.
- Test balanced accuracy for classification; retain F1 as descriptive. For numeric
  targets, test dummy MAE minus model MAE, refitting both on every draw. Other
  regression measures receive no implied significance label.
- Reproduce the historical score **and number of evaluated samples** before
  testing it. Retain an explicit untested row if reproduction fails. Historical
  helpers are loaded from separate commit `19d3059a05ddf8a808ba17c9cd1a49ec0b6a0d41`.
- Repeat preprocessing, splits, purges, inner input/model selection and class-based
  grouping on each null draw. Do not treat the three folds as independent samples
  or use a binomial test on correlated trial predictions.

## Null assumptions

These are exploratory association tests under the following declared
exchangeability assumptions, **not universally exact tests for arbitrary
dependence**. They do not isolate sentiment from lexical/eye-movement confounds or
repair biases in the original preparation. Shared repeated words, session effects
and conditioning on the selected historical roster remain interpretation limits.

| Target | Permutation unit |
|---|---|
| Source-occurrence targets and most numeric targets | Entire sentence label vectors exchanged within dataset/task and equal eligible-word-count strata. All readers of the same occurrence share its null label. |
| Per-reader fixation duration | Entire equal-length sentence label vectors exchanged within each reader and task. |
| Occurrence-median duration | Source-occurrence scheme above; this is a different target from per-reader duration. |
| Reader identity | Reader/sentence blocks relabelled within each shared source sentence. This tests stable recording identity, not recognition on another day. |
| Reading task | Whole task-recording labels exchanged within reader. Task, text and session remain confounded. |
| First/second confirmed fixations | Swap both feature slots for every pair/reader in a source sentence. The pair stays intact in every split. |
| Sentence-length regression | Exchange scalar labels between entire source sentences; variable eligible counts are allowed. |

If fewer than ten usable exchangeable blocks remain, the test is unavailable.
There is no independent-trial shuffle fallback. Deterministic relative-position
vectors, for example, may leave no legitimate between-sentence permutations.

## P-values and reporting

The complete hypothesis inventory is frozen before null fitting. Default B=999;
completed Monte Carlo p=(exceedances+1)/(B+1), including ties. An unavailable null
fit receives +infinity and therefore counts as an exceedance. It is never discarded
or replaced. I/O, checksum and unexpected exceptions abort rather than count as
scientific null draws. Coverage/model ValueErrors retain conservative failure
counts; high failure rates limit interpretation.

A weak test can stop when `(exceedances+1)/(B+1) > .05`: even if all remaining
draws fall below the observed statistic, it cannot pass the original threshold.
Such a test reports final-p bounds, leaves the exact p blank and uses p=1 for
correction. No interim low p is called significant.

Report raw p, BH-FDR and Holm across all inventoried hypotheses within four
families: EEG classification; pre-onset diagnostics; independent/paired non-EEG;
EEG regression. Untested/unavailable hypotheses conservatively contribute p=1.
BH-FDR has dependence assumptions; Holm is valid under arbitrary dependence when
the component p-values are valid. All labels remain provisional until the entire
inventory has been processed. A corrected association on previously examined data
is still exploratory; it is not independent replication.

## Runtime, storage and recovery

New Drive output is capped at 50 MB in
`Thesis/Results/word_sentiment_eeg/v9_significance`. No models or feature copies are
saved. Immutable compressed chunks preserve each completed batch/permutation,
including values and failure flags with checksums. Exact observed conditions also
checkpoint separately. Changed code, labels, feature arrays, roster or protocol
refuse to mix with existing checkpoints.

Nested model search can take multiple Colab sessions. The script pauses after
approximately ten hours; rerun the **same notebook** to continue. Never run two
copies against the same output. A progress-wrapper exit code of zero after that
pause is not proof the whole analysis completed: check the final display and
`complete.json`. Cloud runtime or quota changes may interrupt a session; completed
draws remain usable. The complete-data runtime has not been benchmarked.

`significance_results.csv` contains stable test IDs, original/reconstructed scores,
sample counts, p-values/bounds, corrections, failed-null counts and reasons for
untested rows. It is intended for joining to the workbook after results are read
and checked. Do not star the workbook before this completes.

The numeric-reference compatibility repair handles blank/numeric mixed CSV
columns, including scores and evaluated-sample counts read as strings. It retains
the old protocol and hypothesis inventory for provenance, writes an audited
effective inventory, and preserves original computational signatures. Known
unavailable references may become eligible only after their original score/count
is correctly parsed and reproduced. Existing valid null chunks remain reusable;
newly restored tests must have no earlier null chunks. Previously valid reference
values, test identities and scientific settings cannot change through this repair.

## Validation

Core tests cover shared source labels, reader-specific vectors, whole task blocks,
paired swaps, exact MC arithmetic, early stopping, correction, storage caps and
immutable recovery. Cloud integration compares all seven evaluator types against
their pinned original drivers on synthetic data; also checks reselection under
null labels, score/count agreement and interruption/resume. This validates code
paths, not the exchangeability assumptions of private real data. Real-data score
and count gates are still required in Colab.

Sources: [scikit-learn permutation testing](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.permutation_test_score.html),
[Winkler et al., exchangeability blocks](https://pmc.ncbi.nlm.nih.gov/articles/PMC4010955/),
[Phipson and Smyth, Monte Carlo p-values](https://pubmed.ncbi.nlm.nih.gov/21044043/).
