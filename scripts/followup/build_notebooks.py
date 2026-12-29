"""Write the Colab notebooks from the scripts in this folder."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / 'notebooks'
REVISION = '86e48dd8981abb11da97a3448b2381df8b46901a'

SETUP = f"""import os, subprocess, sys
from pathlib import Path
from google.colab import drive

os.environ.update(MPLBACKEND='Agg', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
drive.mount('/content/drive')
THESIS = Path('/content/drive/MyDrive/Thesis')
if not (THESIS / 'Results/word_sentiment_eeg').is_dir():
    raise FileNotFoundError('This Google account does not have the Thesis folder. Mount the Zyion account.')

REVISION = '{REVISION}'
REPO = Path('/content/word-sentiment-eeg-followup')
if not (REPO / '.git').is_dir():
    subprocess.run(['git', 'init', '-q', str(REPO)], check=True)
subprocess.run(['git', '-C', str(REPO), 'fetch', '-q', '--depth', '1',
                'https://github.com/parmisbathayan/word-sentiment-eeg.git', REVISION], check=True)
subprocess.run(['git', '-C', str(REPO), 'checkout', '-q', '--detach', REVISION], check=True)

CODE = Path('/content/followup')
CODE.mkdir(exist_ok=True)
sys.path.insert(0, str(CODE))
print('Ready')
"""

# number, module, title, needs GPU
NOTEBOOKS = [
    (1, 'word_properties', 'Word properties: removed and balanced', False),
    (2, 'gaze_window', 'EEG only while looking at the word', False),
    (3, 'rsa_more', 'More RSA: sentences, time, readers', False),
    (4, 'vae_checks', 'VAE checks: language in the embedding, one language from the other', True),
    (5, 'rsa_all_readers', 'RSA with and without held-out readers', True),
    (6, 'zuco_best_case', "Word properties in ZuCo's best case", False),
]

# small settings for the first run, which only checks that nothing crashes
QUICK = {
    'word_properties': "seeds=1, sizes=[1, 40, 'max40'], splits=('reader',)",
    'gaze_window': "keep_folder=True, seeds=1, sizes=[1, 40, 'max40'], splits=('reader',)",
    'rsa_more': 'shuffles=99, splits=2, regroupings=1',
    'vae_checks': 'constants=dict(LIMIT=0, RAMP=2), epochs=4, swaps=99, shuffles=20, groupings=1',
    'rsa_all_readers': 'swaps=99, regroupings=1, loss_epochs=2',
    'zuco_best_case': "seeds=1, sizes=[1, 40, 'max40'], splits=('reader',)",
}
# scripts that a notebook needs besides its own
ALSO = {'zuco_best_case': ['word_properties']}


def cell(kind, text):
    item = dict(cell_type=kind, metadata={}, source=text.strip('\n').splitlines(keepends=True))
    if kind == 'code':
        item.update(execution_count=None, outputs=[])
    return item


def build(number, module, title, gpu):
    intro = (HERE / f'{module}.md').read_text()
    cells = [cell('markdown', f'# {number}. {title}\n\n{intro}'), cell('code', SETUP)]
    for name in ('common', *ALSO.get(module, []), module):
        cells.append(cell('code', f'%%writefile /content/followup/{name}.py\n' + (HERE / f'{name}.py').read_text()))
    cells.append(cell('code', f'import common, {module}\n\ncommon.add_repo(REPO)\n'
                              f'common.quick({module}, THESIS, {QUICK[module]})'))
    cells.append(cell('code', f'RESULT = {module}.run(THESIS)'))
    cells.append(cell('markdown', '## Results'))
    cells.append(cell('code', f'{module}.show(THESIS)'))
    cells.append(cell('code', 'from google.colab import files\n\nfiles.download(str(RESULT))'))
    book = dict(cells=cells, nbformat=4, nbformat_minor=5,
                metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                              colab=dict(provenance=[])))
    if gpu:
        book['metadata']['accelerator'] = 'GPU'
        book['metadata']['colab']['gpuType'] = 'T4'
    for i, c in enumerate(cells):
        c['id'] = f'{module}-{i}'
    path = OUT / f'followup_{number}_{module}.ipynb'
    path.write_text(json.dumps(book, indent=1, ensure_ascii=False) + '\n')
    print(path.name)


if __name__ == '__main__':
    for entry in NOTEBOOKS:
        if (HERE / f'{entry[1]}.py').is_file():
            build(*entry)
