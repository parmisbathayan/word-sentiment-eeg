Two small checks, task 1 of both languages (TeCo task 1, ZuCo SR).

**A. Is the language visible in the VAE embedding?**
- A simple classifier learns to tell TeCo from ZuCo on some readers and is tested on readers it never saw (3 reader folds).
- It gets the EEG itself, or the VAE embedding. Single trials, and averages of 40 trials of the same reader (any words).
- The VAEs of the first RSA run are loaded. If they are missing or do not match, the same VAE is trained again.
- If the score on the embedding is above 55%, a second VAE is trained that also tries to hide the language. A new classifier then checks if the language is still visible, and the RSA is repeated with this VAE.
- If it is not above 55%, there is nothing to remove and that part is skipped.
- TeCo and ZuCo also have different readers and different recordings, so "language" here means all of these together.
- Both datasets are first brought to the same overall EEG size, so size alone is not a clue.
- Only 8 readers are tested in each fold, so for the averages a score a little above 50% can be luck.

**B. Can the EEG of one language predict the other?**
- Uses the sentences that exist in both languages (up to 150, the same link as in notebook 3). Each sentence is one EEG average over words and readers.
- A linear model learns to go from the EEG of a sentence in one language to its EEG in the other, and is tested on sentences it never saw (5 folds).
- Score: take two test sentences. Do the predictions fit their own EEG better than each other's? Chance is 50%.
- It is compared with 1,000 runs where the sentence pairs are shuffled, and with a model that only knows the number of words.

**What you get:** `followup_4_results.zip` with `language_check.csv`, `rsa_hidden.csv`, `predict_language.csv`, `history.csv` (training of the second VAE, empty if it was not needed) and `notes.json`.

**Running it:** a GPU is used if there is one, but CPU also works. It should take well under an hour. If it disconnects, run all cells again: finished parts are kept.
