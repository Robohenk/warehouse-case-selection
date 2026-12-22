"""Leakage checks added in the editorial review (version 1.2).

A forecast's features may depend only on events at or before its timestamp in
the same order, and on the training vocabulary. These tests append later
events, change the final outcome and add unrelated orders, then require the
features of every shared earlier prediction row to stay identical.
"""
import unittest
import numpy as np
import pandas as pd

from warehouse import CORE, Design, prepare


def events(rows):
    return pd.DataFrame(rows, columns=["order", "activity", "time"])


def design_for(rows):
    q, x, counts, cum, _ = prepare(events(rows))
    return q, x, Design(q, x, counts, cum)


BASE = [("a", "S", "2024-07-01 08:00:00+00:00"), ("a", "A005", "2024-07-01 08:00:00+00:00"),
        ("a", "A010", "2024-07-01 09:15:00+00:00"), ("a", "A045", "2024-07-01 11:00:00+00:00"),
        ("a", "A120", "2024-07-01 12:00:00+00:00"),
        ("b", "S", "2024-07-01 22:00:00+00:00"), ("b", "A005", "2024-07-01 22:00:00+00:00"),
        ("b", "A010", "2024-07-01 23:30:00+00:00"), ("b", "A120", "2024-07-02 01:00:00+00:00")]


def feature_rows(q, x, d, fit_orders, order, n_rows):
    fit = q.index.isin(fit_orders)
    rows = d.rows(fit)
    target = np.flatnonzero((x.order == order).to_numpy())[:n_rows]
    xtr, xte, names = d.features(rows, target)
    return pd.DataFrame(xte, columns=names)


class Review(unittest.TestCase):
    def test_later_events_do_not_change_earlier_features(self):
        q0, x0, d0 = design_for(BASE)
        later = BASE[:-1] + [("b", "A045", "2024-07-02 06:00:00+00:00"),
                             ("b", "A999", "2024-07-02 07:00:00+00:00"),
                             ("b", "A120", "2024-07-02 09:00:00+00:00")]
        q1, x1, d1 = design_for(later)
        self.assertGreater(q1.loc["b", "k"], q0.loc["b", "k"])
        # Labels change with the new outcome, features of shared rows must not.
        a = feature_rows(q0, x0, d0, ["a"], "b", int(q0.loc["b", "k"]))
        b = feature_rows(q1, x1, d1, ["a"], "b", int(q0.loc["b", "k"]))
        pd.testing.assert_frame_equal(a, b)
        self.assertFalse(np.allclose(x0.loc[x0.order == "b", "target"].to_numpy(),
                                     x1.loc[x1.order == "b", "target"].to_numpy()[:2]))

    def test_other_orders_and_unseen_activities_do_not_leak(self):
        q0, x0, d0 = design_for(BASE)
        extra = BASE + [("c", "S", "2024-07-03 10:00:00+00:00"), ("c", "A005", "2024-07-03 10:00:00+00:00"),
                        ("c", "A777", "2024-07-03 10:30:00+00:00"), ("c", "A120", "2024-07-03 11:00:00+00:00")]
        q1, x1, d1 = design_for(extra)
        for order in ("a", "b"):
            k = int(q0.loc[order, "k"])
            pd.testing.assert_frame_equal(feature_rows(q0, x0, d0, ["a"], order, k),
                                          feature_rows(q1, x1, d1, ["a"], order, k))
        # An activity absent from training is mapped to the unknown column, not given its own input.
        c = feature_rows(q1, x1, d1, ["a"], "c", int(q1.loc["c", "k"]))
        self.assertNotIn("now_A777", c.columns)
        self.assertEqual(c["now_UNKNOWN"].tolist(), [0.0, 1.0])
        self.assertEqual(c["cum_UNKNOWN"].tolist(), [0.0, 1.0])

    def test_first_forecast_uses_clock_and_first_group_only(self):
        q, x, d = design_for(BASE)
        first = x[x["index"] == 1][CORE]
        self.assertEqual(first.elapsed.tolist(), [0.0, 0.0])
        self.assertEqual(first.gap.tolist(), [0.0, 0.0])
        self.assertEqual(first.hour.tolist(), [8, 22])


if __name__ == "__main__":
    unittest.main()
