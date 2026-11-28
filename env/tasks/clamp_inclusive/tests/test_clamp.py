import unittest

import starter


class ClampTests(unittest.TestCase):
    def test_inclusive_ends(self):
        self.assertEqual(starter.clamp(5, 0, 5), 5)
        self.assertEqual(starter.clamp(0, 0, 5), 0)

    def test_inside_and_outside(self):
        self.assertEqual(starter.clamp(3, 0, 5), 3)
        self.assertEqual(starter.clamp(-1, 0, 5), 0)
        self.assertEqual(starter.clamp(9, 0, 5), 5)

    def test_reversed_bounds(self):
        with self.assertRaises(ValueError):
            starter.clamp(1, 2, 1)


if __name__ == "__main__":
    unittest.main()
