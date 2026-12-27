"""CLI parsing of bench/timing.py (no CUDA needed for the parser)."""

import unittest

from bench.timing import MODES, parse_args


class TestTimingCli(unittest.TestCase):
    def test_defaults(self):
        a = parse_args(["--dataset", "d.json"])
        self.assertEqual(a.modes, ",".join(MODES))
        self.assertEqual(a.p, 0.2)
        self.assertEqual(a.check_layer, 1)
        self.assertEqual(a.n, 3)

    def test_overrides(self):
        a = parse_args(["--dataset", "d.json", "--n", "5", "--p", "0.3",
                        "--modes", "prophetkv,full", "--start", "10"])
        self.assertEqual(a.n, 5)
        self.assertEqual(a.p, 0.3)
        self.assertEqual(a.modes, "prophetkv,full")
        self.assertEqual(a.start, 10)


if __name__ == "__main__":
    unittest.main()
