"""Run the complete sentiment suite on one, two or five Colab CPU runtimes."""
import json
from pathlib import Path
import subprocess
import sys
import time

from colab_progress import run_with_progress
from sentiment_averaging_experiments import OUT, POLARITY
from sentiment_averaging_inputs import Study, load_inputs, with_refixations
from word_sentiment_eeg.common import file_digest, write_json

RESULTS = Path('Results/word_sentiment_eeg')
PARALLEL = {2: 'parallel_two_v1', 5: 'parallel_five_v1'}


def prepare_refixations(thesis):
    out = thesis / RESULTS / OUT
    meta, values = load_inputs(thesis, out)
    try:
        study = Study.from_cache(meta, values, 'teco', 'task1', POLARITY, '')
        with_refixations(study, thesis, out, meta)
    except FileNotFoundError as error:
        print(f'All-fixation preparation could not finish: {error}', flush=True)
    except ValueError as error:
        if str(error) not in {'No valid later fixations were recovered',
                              'Missing required labels for teco/task1/sentiment_binary'}:
            raise
        print(f'All-fixation preparation could not finish: {error}', flush=True)


def run_suite(thesis, worker='single', progress=run_with_progress, *, workers=2):
    if workers not in PARALLEL:
        raise ValueError('Parallel mode requires 2 or 5 workers')
    roster = tuple('ABCDE'[:workers])
    if worker != 'single' and worker not in roster:
        raise ValueError(f'Unknown worker {worker}; expected one of {roster}')
    window_worker = 'B'
    fixation_worker = 'B' if workers == 2 else 'C'
    out = thesis / RESULTS / OUT
    command = [sys.executable, '-u', str(Path(__file__).with_name('sentiment_averaging_experiments.py')),
               '--thesis-root', str(thesis)]
    signals = out / PARALLEL[workers]
    manifest = out / 'inputs/complete.json'

    def stage(experiment, name, *options, optional=False):
        try:
            progress(command + ['--experiment', experiment, *options],
                     out / 'status' / f'{name}.json', activity=name.replace('_', ' '))
        except subprocess.CalledProcessError:
            if not optional:
                raise
            print(f'{name} is unavailable. Continuing with the saved inputs that passed validation.', flush=True)

    def fit(experiment, index=None, followup=False):
        suffix = f'_{index}_{workers}' if index is not None else '_0_1'
        params = ['--minutes', 'inf']
        if index is not None:
            params += ['--shard', str(index), '--shards', str(workers)]
        if followup:
            suffix = '_zuco'
            params += ['--zuco-followup']
        stage(experiment, experiment + suffix, *params)

    def signal(name, detail=''):
        marker = signals / f'{name}.json'
        write_json(marker, dict(name=name, detail=detail,
                                input_sha256=file_digest(manifest) if manifest.is_file() else None))

    def wait_for(name, peer):
        expected = signals / f'{name}.json'
        failed = signals / f'{peer}_failed.json'
        print(f'Waiting for worker {peer} to finish {name}. All workers must mount the same Thesis folder.', flush=True)
        next_log = time.monotonic() + 60
        while True:
            try:
                if expected.is_file() and manifest.is_file():
                    data = json.loads(expected.read_text())
                    if data['input_sha256'] == file_digest(manifest):
                        return
                if failed.is_file():
                    detail = json.loads(failed.read_text())['detail']
                    raise RuntimeError(f'Worker {peer} stopped: {detail}. Rerun that notebook, then rerun this one.')
            except (OSError, json.JSONDecodeError):
                pass
            if time.monotonic() >= next_log:
                print(f'Still waiting for worker {peer}: {name}.', flush=True)
                next_log = time.monotonic() + 60
            time.sleep(10)

    def exact_windows():
        stage('windows', 'Prepare_exact_EEG_windows', optional=True)

    def report():
        stage('report', 'Save_workbook_CSVs_and_plots')

    if worker == 'single':
        stage('prepare', 'Verify_and_prepare_sentiment_inputs')
        fit('E1')
        fit('E2')
        exact_windows()
        fit('E3')
        fit('E3', None, True)
        fit('E4')
        fit('E5')
        report()
        return

    index = roster.index(worker)
    (signals / f'{worker}_failed.json').unlink(missing_ok=True)
    try:
        if worker == 'A':
            stage('prepare', 'Verify_and_prepare_sentiment_inputs')
            stage('E1', 'Initialize_parallel_checkpoint_protocol',
                  '--shard', '0', '--shards', str(workers), '--minutes', 'inf', '--max-jobs', '0')
            signal('inputs_ready')
        else:
            wait_for('inputs_ready', 'A')

        if worker == window_worker:
            exact_windows()
            signal('exact_windows_ready')
        if worker == fixation_worker:
            progress([sys.executable, '-u', __file__, '--prepare-refixations', str(thesis)],
                     out / 'status/Prepare_later_fixations.json', activity='Prepare reusable later-fixation inputs')
            signal('refixations_ready')

        for experiment in ('E1', 'E2', 'E4'):
            fit(experiment, index)
        for marker, owner in (('exact_windows_ready', window_worker), ('refixations_ready', fixation_worker)):
            if owner != worker:
                wait_for(marker, owner)
        fit('E3', index)

        if worker == 'A':
            for peer in roster[1:]:
                wait_for(f'worker_{peer}_complete', peer)
            fit('E3', None, True)
            fit('E5')
            report()
        signal(f'worker_{worker}_complete')
    except (Exception, KeyboardInterrupt) as error:
        signal(f'{worker}_failed', str(error) or type(error).__name__)
        raise


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--prepare-refixations':
        prepare_refixations(Path(sys.argv[2]))
    else:
        raise SystemExit('Open the sentiment averaging notebook to start the suite.')
