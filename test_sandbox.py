import unittest
from unittest.mock import patch

import pandas as pd
from fastapi import HTTPException

from sandbox import isolated


class Isolation(unittest.TestCase):
    df = pd.DataFrame({"C0": ["a", "a", "b"], "C1": [1, 2, 6]})

    def test_group_filter_plot(self):
        r = isolated("""result = df[df['C1'] > V0].groupby('C0')['C1'].sum()
print(result)
plt.bar(result.index, result.values)""", self.df, {"V0": 1})
        self.assertEqual(r["table"]["data"], [["a", 2], ["b", 6]])
        self.assertEqual(set(r["charts"]), {"png", "pdf"})
        self.assertIn("6", r["stdout"])

    def test_restricted(self):
        for code in ["import os", "result = pd.read_csv('/etc/passwd')", "print(df.__class__)",
                     "df.to_csv('/tmp/a')", "open('x')", "import socket", "import subprocess"]:
            with self.subTest(code=code), self.assertRaises(HTTPException) as error:
                isolated(code, self.df, {})
            self.assertEqual(error.exception.status_code, 422)

    def test_timeout(self):
        with self.assertRaises(HTTPException) as error:
            isolated("result = df", self.df, {}, timeout=0.5)
        self.assertEqual(error.exception.status_code, 408)

    @patch("sandbox.DOCKER", ["missing-analysis-engine"])
    def test_missing(self):
        with self.assertRaises(HTTPException) as error:
            isolated("result = df", self.df, {})
        self.assertEqual(error.exception.status_code, 503)
