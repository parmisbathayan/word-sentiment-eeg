**Question.** Notebook 1 used the reference classifier, where ZuCo is weak. What is left of the neutral vs nonneutral score in the setup that was best for ZuCo?

**How.** The same as notebook 1, for neutral vs nonneutral with unseen readers and unseen sentences. The only change is stronger regularization in the logistic regression, C = 0.01 instead of C = 1. Of the four setups tried for ZuCo task 1, this one gave the highest scores. TeCo is run in the same way.

**What you get.** `scores.csv`, `balance.csv` and `notes.json` in one small zip, with the same columns as notebook 1. The run also compares its normal scores with the old ones for C = 0.01.

**How to read it.** Compare balanced with cut, as in notebook 1. This setup was chosen after looking at the test scores, so it shows the best case for ZuCo and not a new independent test.

**Running.** CPU is enough. If Colab disconnects, run all cells again. Finished seeds are kept.
