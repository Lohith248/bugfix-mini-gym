import unittest

import starter


class CsvTests(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(starter.split_csv_line("a,b,c"), ["a", "b", "c"])

    def test_quoted_comma(self):
        self.assertEqual(starter.split_csv_line('a,"b,c",d'), ["a", "b,c", "d"])

    def test_quoted_only(self):
        self.assertEqual(starter.split_csv_line('"a,b"'), ["a,b"])


if __name__ == "__main__":
    unittest.main()
