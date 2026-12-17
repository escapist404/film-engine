import unittest

import numpy as np

from film_engine.tools.audit_master import dropout_area, periodic_dropouts


class PeriodicDropouts(unittest.TestCase):
    def test_black_rail_returns_next_frame(self):
        base = np.full((100, 100), 44, dtype=np.uint8)
        dark = base.copy()
        dark[10:20, 10:20] = 0
        self.assertAlmostEqual(dropout_area(base, dark, base), .01)
        self.assertEqual(dropout_area(base, dark, dark), 0)

    def test_cross_rate(self):
        for fps in (30, 60):
            frames = list(range(2, fps, 8 * fps // 60))
            areas = np.zeros(fps)
            areas[frames] = .04
            self.assertEqual(periodic_dropouts(areas, fps), frames)

    def test_reject_single_peak_and_long_edges(self):
        areas = np.zeros(200)
        areas[8] = .9
        areas[50:150] = .01
        self.assertEqual(periodic_dropouts(areas, 60), [])
