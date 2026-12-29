Three small RSA experiments on task 1 (TeCo task 1 and ZuCo SR). RSA asks which EEG patterns are similar to each other.

**1. Same sentences in two languages.** The TeCo sentences are translations of ZuCo sentences. We scale the EEG within each reader, average each sentence over all words and readers, and make one sentence-by-sentence similarity matrix per language. Then we correlate the two matrices.
- Test: mix up the sentences of one side 9,999 times (random pairs of sentences trade places).
- Repeated with the difference in sentence length taken out.
- For comparison, the readers of one language are split in two halves (20 random splits) and the two halves are correlated.
- Inputs: 0-800 ms, 200-400 ms, and the EEG before the look.

**2. RSA over time.** The same RSA as before (40-trial averages, 3 groups of unseen readers, 3 regroupings), repeated for each 100 ms from -200 to 800 ms. First the old 0-800 ms scores are computed again, to check that nothing changed.

**3. Each reader.** One score per reader: do this reader's 40-trial averages look more like the other readers' averages with the same label? Done with readers of the same language and of the other language.

In 2 and 3 the test swaps the labels of whole readers 9,999 times. All p-values are two-sided. In 2 they are FDR corrected within each target.

**You get:** `sentence_matrices.csv`, `rsa_time.csv`, `rsa_readers.csv`, `rsa_readers_mean.csv` and `notes.json` (counts, what was left out and why). They are in one zip that downloads at the end.

**Runtime:** CPU is enough, no GPU. It uses the EEG values already saved on Drive.

**If Colab disconnects:** run all cells again. Finished parts are kept and skipped.
