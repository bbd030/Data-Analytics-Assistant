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

    def test_precision_missing_and_group_keys(self):
        df = pd.DataFrame({"C0": ["a", "a", "b"], "C1": [1e-16, None, 1.12345678912345]})
        r = isolated("result=df.groupby('C0')[['C1']].mean()", df, {})
        self.assertEqual(r["table"]["columns"], ["C0", "C1"])
        self.assertEqual(r["table"]["data"], [["a", 1e-16], ["b", 1.12345678912345]])
        self.assertEqual(r["shape"], [2, 2])

    def test_non_finite_input_is_not_silently_dropped(self):
        with self.assertRaises(HTTPException) as exc:
            isolated("result=df['C0'].mean()", pd.DataFrame({"C0": [1, float("inf")]}), {})
        self.assertEqual(exc.exception.status_code, 422)

    def test_missing_dates(self):
        df = pd.DataFrame({"C0": [pd.Timestamp("2026-01-01"), pd.NaT]})
        result = isolated("result=df['C0'].isna().sum()", df, {})
        self.assertEqual(result["table"]["data"], [[1]])

    def test_aggregate_names_are_restricted(self):
        self.assertEqual(isolated("result=df['C1'].agg(['min','max'])", self.df, {})["table"]["data"],
                         [["min", 1], ["max", 6]])
        with self.assertRaises(HTTPException) as exc:
            isolated("result=df['C1'].agg('unique')", self.df, {})
        self.assertEqual(exc.exception.status_code, 422)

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
