**Question.** Do sentiment scores change when we use only the EEG recorded while the eyes are on the word?

**How.** For each trial, the EEG is averaged from landing on the word until the eyes leave it (end of the first fixation, at most 800 ms). The classifier, splits and 10 seeds are the same as before, for TeCo task 1 and ZuCo SR. All inputs use the same trials.

- **look:** mean while looking, 6 scalp regions.
- **look_elec:** mean while looking, every electrode.
- **mean800:** mean over the full 800 ms, 6 regions. Same number of values as look.
- **full48:** the input used before, 6 regions x 8 time steps.
- **pre:** EEG before the word.

The same inputs are also tested on short or long looking time (under 200 ms or not). This shows if an input still carries looking time.

**What you get.** `scores.csv`, `coverage.csv` (how many trials are missing a looking time, capped at 800 ms or under 50 ms, per reader) and `notes.json`, in one small zip.

**Running.** CPU is enough. The first part reads the saved EEG from Drive, one reader at a time, and this is the slow part. If Colab disconnects, run all cells again. Finished readers and seeds are kept.
