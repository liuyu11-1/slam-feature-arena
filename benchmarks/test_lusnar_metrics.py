"""Geometry metrics must be independent of the selected matcher."""
import numpy as np

from benchmarks.evaluate import coverage, redetect
from benchmarks.report import summarize


def test_coverage_and_redetection():
    xy = np.array([[0, 0], [1, 2], [2, 1], [511, 511]], dtype=float)
    assert coverage(xy, 512) == (2, 1)
    assert coverage(xy[:0], 512) == (0, 0)
    projected = np.vstack([xy, [np.nan, np.nan]])
    assert redetect(projected, xy[:1]) == (4, 1)
    assert redetect(projected, xy) == (4, 4)
    assert redetect(projected, xy[:0]) == (4, 0)
    assert redetect(projected, np.array([[508, 511]])) == (4, 1)


def test_pooled_precision_excludes_unscorable_matches():
    base = dict(case="stereo", detector="test", matcher="test", raw=10, correct_near20=0,
                correct_cells=1, correct1=0, pair_ms=20, match_ms=2)
    rows = [dict(base, correct=1, scored=1), dict(base, correct=4, scored=9)]
    summary, = summarize(rows, matching=True)
    assert summary["percent"] == 50
    assert summary["correct"] == 2.5
    assert summary["n"] == 2
