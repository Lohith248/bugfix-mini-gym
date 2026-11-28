import unittest

import starter


class WrapTests(unittest.TestCase):
    def test_negative(self):
        self.assertEqual(starter.wrap_index(-1, 5), 4)

    def test_positive_wrap(self):
        self.assertEqual(starter.wrap_index(5, 5), 0)
        self.assertEqual(starter.wrap_index(0, 5), 0)

    def test_bad_length(self):
        with self.assertRaises(ValueError):
            starter.wrap_index(1, 0)


if __name__ == "__main__":
    unittest.main()
