import unittest

import cv2
import numpy as np

from detector import Detector
from setup_assets import ASSETS


class DetectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Detector()
        cls.frame = cv2.cvtColor(cv2.imread(str(ASSETS / "dog.jpg")), cv2.COLOR_BGR2RGB)

    def test_objects(self):
        output, rows = self.model.annotate(self.frame)
        self.assertEqual(output.shape, self.frame.shape)
        self.assertFalse(np.array_equal(self.frame, output))
        self.assertTrue({"dog", "bicycle"} <= {label for label, _ in rows})

    def test_high_threshold(self):
        output, rows = self.model.annotate(self.frame, 1.0)
        self.assertEqual(rows, [])
        np.testing.assert_array_equal(output, self.frame)

    def test_blank(self):
        _, rows = self.model.annotate(np.zeros_like(self.frame))
        self.assertEqual(rows, [])
