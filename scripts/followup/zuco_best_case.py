"""Notebook 1 again for neutral vs nonneutral, with the classifier that was best for ZuCo."""
import word_properties

NAME = 'zuco_best_case'
BEST = dict(C=.01, number=6, targets=('neutral_nonneutral',))


def run(thesis, splits=('reader', 'sentence'), **small):
    # own folder, so the seeds of notebook 1 stay as they are
    before, word_properties.NAME = word_properties.NAME, NAME
    try:
        return word_properties.run(thesis, splits=splits, **BEST, **small)
    finally:
        word_properties.NAME = before


def show(thesis):
    before, word_properties.NAME = word_properties.NAME, NAME
    try:
        word_properties.show(thesis)
    finally:
        word_properties.NAME = before
