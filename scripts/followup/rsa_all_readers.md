**Questions.** Does the RSA result change when no readers are held out? Does it change when every reader gives as many averages as possible?

**How.** Two versions of the same RSA, for task 1 (TeCo task 1 and ZuCo SR):
- **held out:** as before. PCA and the VAE learn from some readers, and the RSA uses the other readers. There are 3 groups of 4 test readers per language, so 3 matrices.
- **all readers:** PCA and the VAE learn from all 24 readers, and all of them go into one matrix, with 12 readers per language.

Each version is made with two limits:
- **4:** as before, at most 4 averages per reader and label. Most ZuCo trials are then not used.
- **none:** every reader gives as many averages of 40 trials as possible, still the same number for both labels.

The first RSA run already saved both kinds of models and their scores, with the limit of 4, but the all-readers scores had no p-value over the three regroupings. This notebook loads the saved models, makes the same matrices again, checks the scores against the saved ones, and adds the test. A model is trained again only if its file is missing, and `notes.json` says so. No model ever saw a sentiment label.

Everything else is the same in both: averages of 40 trials, 3 regroupings, pairs from the same reader skipped, labels swapped for whole readers 9,999 times, two-sided. Inputs are the EEG, PCA and the VAE, at 0-800 ms and 200-400 ms, for neutral vs nonneutral and polarity.

At the end, the six held-out VAEs are trained once more with the same data and seeds, only to save the training loss in its parts (reconstruction error and KL) for the loss plot; the RSA does not use them.

**How to read it.** Compare the rho values, and report both limits and both versions, not only the higher one. Without a limit, readers with more trials count more. A bigger matrix can also give a smaller p without a stronger pattern.

For the EEG almost nothing is learned, only its scale. So a change in the EEG rows comes mostly from using one big matrix. If PCA or the VAE change much more than the EEG, that comes from learning on the same readers. The differences themselves are not tested.

**What you get.** `rsa_versions.csv` (all versions, with p, q, the number of rows and the fewest and most rows per reader, both labels together; q is corrected within one version and one limit, 36 tests), `rsa_versions_detail.csv` (every matrix), `vae_loss.csv` (loss per epoch) and `notes.json`, in one small zip.

**Running.** The RSA needs no GPU. Use a T4 GPU anyway: the first VAEs were trained on one, and only then can the loss curves come out the same. If Colab disconnects, run all cells again. Finished parts are kept.
