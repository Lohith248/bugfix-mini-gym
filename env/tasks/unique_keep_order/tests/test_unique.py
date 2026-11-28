import unittest

import starter


class UniqueTests(unittest.TestCase):
    def test_keeps_first_order(self):
        self.assertEqual(starter.unique_keep_order([1, 2, 1, 3]), [1, 2, 3])

    def test_single_item(self):
        self.assertEqual(starter.unique_keep_order([7]), [7])

    def test_empty(self):
        self.assertEqual(starter.unique_keep_order([]), [])


if __name__ == "__main__":
    unittest.main()
