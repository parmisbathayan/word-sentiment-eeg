**Question.** Emotional words are longer, rarer and placed differently than neutral words. Does the EEG score stay when these three differences are gone?

**How.** The same classifier, splits and 10 seeds as before, for TeCo task 1 and ZuCo SR.

- **normal:** as before.
- **removed:** the part of the EEG that length, frequency and position explain is taken out (learned on training trials only). Now also for the EEG before the word.
- **balanced:** for each reader, all classes get the same number of words with the same length, the same count in the dataset and the same quarter of the sentence. Done separately in training and test.
- **cut:** normal trials cut at random to the size of balanced. This shows what only having fewer trials does.

Each is tested with the EEG after the word and the EEG before the word. A classifier that sees only the three word properties is also run. On balanced trials it should be near chance, which shows that the balancing worked.

**What you get.** `scores.csv` (all scores), `balance.csv` (mean length, frequency and position per class) and `notes.json`, in one small zip. The run also compares its normal and removed scores with the old ones.

**How to read it.** Compare balanced with cut. They have the same number of trials, so a difference comes from the word properties. With large averages, removed can also take away real sentiment effects, because after averaging the classes and the word properties are almost the same thing. For removed, use 40 and not max40: with max40 the score can be a few points above chance without any sentiment effect.

Balanced has far fewer trials, so some large averages are not possible. These rows are kept and give the reason.

**Running.** CPU is enough. If Colab disconnects, run all cells again. Finished seeds are kept.
