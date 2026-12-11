"""Regression checks for fixation alignment and the reader-level within estimator."""
import unittest

import numpy as np

from word_sentiment_eeg.gaze import align, coefficients, sufficient_statistics


class GazeTest(unittest.TestCase):
    def setUp(self):
        self.hz = 1000
        self.t = np.arange(1800)
        self.beta = np.array([[.12, -.13, .01], [-.3, .2, .03]])

    def sentence(self, xy, intercept, clock='ms'):
        raw = (xy @ self.beta + intercept).T
        segments = []
        for k, onset in enumerate((100, 450, 800, 1150, 1500)):
            ticks = self.t[onset:onset+120] + 50000
            if k == 3:
                ticks = ticks + 250
            if clock == 's':
                ticks = ticks / 1000
            et = np.column_stack((ticks, xy[onset:onset+120]))
            segments.append(([raw[:, onset:onset+120].copy()], [et]))
        gaze, firsts = align(raw, segments, self.hz, (clock,))
        self.assertEqual(firsts, [100, 450, 800, 1150, 1500])
        self.assertEqual(gaze.inliers, 4)
        self.assertEqual((gaze.start, gaze.stop), (100, 1620))
        return raw, gaze

    def test_interpolation_and_sentence_intercepts(self):
        # Piecewise-linear x/y are fully recoverable across the fixation gaps.
        xy = np.column_stack((self.t * .5, 20 + np.maximum(self.t - 465, 0) * .3))
        parts = [self.sentence(xy, [22., 19., 18.]),
                 self.sentence(xy + [500, 100], [-55., -95., 3.], 's')]
        xx, cross = zip(*(sufficient_statistics(raw, gaze) for raw, gaze in parts))
        beta = coefficients(sum(xx), sum(cross))
        np.testing.assert_allclose(beta, self.beta, atol=1e-10)
        for raw, gaze in parts:
            voltage = raw[:, gaze.start:gaze.stop]
            corrected = voltage - (gaze.centered @ beta).T
            np.testing.assert_allclose(corrected.mean(axis=1), voltage.mean(axis=1), atol=1e-9)
            self.assertLess(np.abs(corrected - corrected.mean(axis=1, keepdims=True)).max(), 1e-9)

    def test_unpaired_eye_segments_are_not_shifted(self):
        raw = np.vstack((self.t ** 2, self.t ** 3)).astype(float)
        wave = raw[:, 100:170].copy()
        gaze, onsets = align(raw, [([wave], [])], self.hz)
        self.assertIsNone(gaze)
        self.assertEqual(onsets, [100])


if __name__ == '__main__':
    unittest.main()
