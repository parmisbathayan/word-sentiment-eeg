"""Build the three small CPU entry notebooks, reusing the audited cloud bootstrap."""
import argparse,json
import re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def cell(kind,identity,text):
    result=dict(cell_type=kind,id=identity,metadata={},source=text.splitlines(keepends=True))
    if kind=='code':result.update(execution_count=None,outputs=[])
    return result


def build(revision):
    if not re.fullmatch(r'[0-9a-f]{40}',revision):raise ValueError('Use a full immutable 40-character commit SHA')
    original=json.loads((ROOT/'notebooks/v9_significance.ipynb').read_text())
    runtime=''.join(original['cells'][1]['source'])
    bootstrap=''.join(original['cells'][2]['source'])
    bootstrap=bootstrap.replace("OUT=THESIS/'Results/word_sentiment_eeg/v9_significance'","OUT=THESIS/'Results/word_sentiment_eeg/v9_significance_practical'")
    bootstrap=bootstrap.replace("REPO=Path('/content/word-sentiment-eeg-v9-significance')","REPO=Path('/content/word-sentiment-eeg-v9-significance-practical')")
    bootstrap=bootstrap.replace("CODE_REVISION='91d1e90712ff356dddc4f70daf9b76fa9f1214e1'",f"CODE_REVISION='{revision}'")
    # pip reuses cloud caches and skips already-satisfied versions. Nothing is installed on the Mac.
    quota="""auth.authenticate_user()
import google.auth
from google.auth.transport.requests import AuthorizedSession
credentials,_=google.auth.default()
response=AuthorizedSession(credentials).get('https://www.googleapis.com/drive/v3/about',params={'fields':'storageQuota,user(emailAddress)'},timeout=30)
response.raise_for_status();about=response.json();quota=about['storageQuota']
print('Authorized account:',about.get('user',{}).get('emailAddress','unavailable'),flush=True)
# All three accounts use the SAME shared Thesis folder (a My Drive shortcut works).
if not THESIS.is_dir():
    raise FileNotFoundError('Add a shortcut to the shared Thesis folder in this account’s My Drive, named Thesis. Do not copy its contents.')
if 'limit' not in quota:
    raise RuntimeError('Cannot verify free Drive quota. No experiments started.')
FREE_DRIVE_BYTES=max(0,int(quota['limit'])-int(quota.get('usage',0)))
required=['teco_other_targets','teco_sentiment_unseen_readers','linguistic_targets','teco_average40','teco_spatial40','teco_classification_sweep','experiment_review_followup']
missing=[name for name in required if not (THESIS/'Results/word_sentiment_eeg'/name/'complete.json').is_file()]
if missing:raise RuntimeError('Shared historical results not visible: '+', '.join(missing))
PART_OUT=OUT/f'part{PART}'
PART_OUT.mkdir(parents=True,exist_ok=True)
probe=PART_OUT/'write_access_probe.tmp'
try:
    probe.write_text('write access verified');probe.unlink()
except OSError as error:
    raise RuntimeError('This account needs edit access to the shared Thesis folder; no data need copying.') from error
used=sum(p.stat().st_size for p in PART_OUT.rglob('*') if p.is_file())
if FREE_DRIVE_BYTES<max(0,14_000_000-used):raise RuntimeError('Reserve at most 14 MB free per worker.')
print(f'Part {PART}/3. Shared source folder: {THESIS}. Separate output: {PART_OUT}',flush=True)
print('Maximum new outputs across all parts and merged summary: 47 MB. No EEG or feature copies.',flush=True)
"""
    for part in [1,2,3]:
        intro=f"""# V9 significance · Part {part} of 3

**CPU / hardware accelerator None → Run all. Run each part in a different Google account.** All accounts must have edit access to the same shared `Thesis` folder, visible through a My Drive shortcut named `Thesis`.

Stop the older `v9_significance` run before starting these. Keep its files: compatible completed null draws are reused after code, dependency, source and label checks. Each part has its own output folder. Never run two copies of the same part simultaneously.

**Practical tradeoff**
- **199 shuffles**, rather than 999; minimum reported Monte Carlo p = .005. Scores close to .05 get a Monte Carlo uncertainty flag. This interval describes shuffle uncertainty, not uncertainty in the effect size.
- Preset EEG models and controls use the original three outer folds, preprocessing, overlap purge, trial averages and classifier refits. Unused inner searches are omitted. Saved balanced accuracy **and number of evaluated samples must reproduce** first. A mismatch stays untested.
- Full input/model reselection is retained for **one averaged primary holdout per main target**, selected by available coverage, not by the largest observed score. Other selected-model scores remain descriptive. Numeric tests cover Ridge alpha=1 and its pre-onset control; other regressors remain descriptive.
- Reader identity and frequent-word identity use unseen sentences for their primary selected-model test. Other targets use unseen readers. Prefer exact40, then Max40, then 10 only if the earlier condition was unavailable. The scope and all original hypotheses are saved before testing.

**Time:** expect hours per part, not days. A cloud benchmark with synthetic TeCo-sized inputs took about 0.3–2 seconds per preset shuffle and 4–5 seconds per averaged selection shuffle. Real data, larger ZuCo pools, Drive speed and model convergence can change this. Progress shows condition x/y, shuffle x/199 and a timing estimate for the current condition. A five-hour session limit saves a checkpoint; rerun this same part if needed.

**What p-values mean:** exploratory association under the original sentence/reader/recording exchangeability assumptions. Whole source occurrences move together across reader replicas. All source-unit, purge and averaging rules are retained. Failed null fits count against significance. A weak test stops early only when its final p must exceed .05; it reports a bound rather than an invented exact p-value. BA is the classification statistic; macro-F1 remains descriptive. Numeric tests use MAE improvement over the refitted median dummy.

Known labels form the averages, so averaged scores are not individual-word prediction accuracy. Reader identity may identify recording/session; task is confounded with text/session. These tests do not establish sentiment beyond word properties or causal brain effects.

**Merge:** after all three parts finish, rerun the **last cell of Part 1**. It verifies the three completed outputs and adds global raw-p, BH-FDR and Holm columns using the full original hypothesis families. No per-part final significance labels. Old scores and Excel files are unchanged.
"""
        run=f"""sys.path.insert(0,str(REPO/'scripts'))
from colab_progress import run_with_progress
command=[str(PYTHON),'-u',str(REPO/'scripts/v9_significance_practical.py'),
         '--thesis-root',str(THESIS),'--historical-root',str(HISTORICAL),
         '--output',str(OUT),'--part',str(PART),'--free-drive-bytes',str(FREE_DRIVE_BYTES),
         '--max-hours','5']
run_with_progress(command,PART_OUT/'runtime_status.json',activity=f'V9 significance part {{PART}}/3: CPU, checkpointed')
"""
        display="""import pandas as pd
from IPython.display import display,Markdown
path=PART_OUT/'results.csv'
if path.is_file():
    results=pd.read_csv(path,keep_default_na=False)
    final=(PART_OUT/'complete.json').is_file()
    display(Markdown('**This part is complete.**' if final else '**Checkpoint saved; rerun this same part to continue.**'))
    display(results.groupby('status').size().rename('Number of statistics').to_frame())
    cols=['target','mode','size','variant','reference_statistic','status','p_mc','mc_threshold_uncertain','n_permutations','imported_null_draws']
    display(results[[c for c in cols if c in results]])
    print('Per-part p-values are provisional until the three parts are merged.',flush=True)
else:
    print('No results table yet; read the last error above.',flush=True)
"""
        merge="""# Run this cell again AFTER all three parts finish. No training or permutations are repeated.
subprocess.run([str(PYTHON),str(REPO/'scripts/v9_significance_practical.py'),
                '--output',str(OUT),'--merge'],check=True,env=dict(os.environ,MPLBACKEND='Agg'))
merged=OUT/'merged/significance_results.csv'
if merged.is_file():
    merged_results=pd.read_csv(merged,keep_default_na=False)
    display(Markdown('**Merged results ready for workbook review.**'))
    display(merged_results.groupby('status').size().rename('Number of statistics').to_frame())
    cols=['target','batch','mode','size','variant','reference_statistic','p_mc','mc_threshold_uncertain','q_bh','p_holm','marker']
    display(merged_results[[c for c in cols if c in merged_results]])
    print('Final results:',merged,flush=True)
else:
    print('Other parts are not complete yet. Rerun only this cell when they finish.',flush=True)
"""
        cells=[cell('markdown','practical-intro',intro),cell('code','practical-cpu',f'PART={part}\n'+runtime),
            cell('code','practical-setup',bootstrap),cell('code','practical-drive',quota),
            cell('code','practical-run',run),cell('code','practical-results',display)]
        cells.append(cell('code','practical-merge',merge) if part==1 else cell('markdown','practical-done',
            'After all three parts finish, rerun the last cell of **Part 1** to merge them. No additional experiments run in the merge.\n'))
        notebook=dict(cells=cells,metadata=dict(colab=dict(name=f'v9_significance_part{part}.ipynb',provenance=[]),
            kernelspec=dict(display_name='Python 3',name='python3'),language_info=dict(name='python')),nbformat=4,nbformat_minor=5)
        (ROOT/f'notebooks/v9_significance_part{part}.ipynb').write_text(json.dumps(notebook,indent=1)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('revision');build(parser.parse_args().revision)
