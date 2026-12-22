"""Hand-computable edge cases for the exploratory checks."""
import unittest
import numpy as np
import pandas as pd

from alternatives import baseline_series
from audit_scores import before_midnight, phase_table
from refit_checks import compare, windows
from short_orders import nested_masks
from verify import forecast_times
from warehouse import DAY


class Followup(unittest.TestCase):
    def test_exact_terminal_marker(self):
        batches={4:["S","A005"],6:["A1206"],9:["A020","A120"]}
        self.assertEqual(forecast_times(batches),[4,6])
        self.assertEqual(forecast_times({4:["S"],6:["A1206"]}),[4,6])

    def test_before_midnight(self):
        t=np.array([20,DAY-1,DAY,DAY+1])
        np.testing.assert_array_equal(before_midnight(np.array([1]*4),t),[True,True,False,False])
        with self.assertRaises(ValueError):
            before_midnight(np.array([21]),np.array([20]))

    def test_renormalizing_is_not_an_additive_contribution(self):
        # a has one error change -2 and b has two, +8 on arrival date and +4 later.
        frame=pd.DataFrame(dict(order=["a","b","b"],day=[0,0,0],
                                start_utc_s=[1,1,1],time_utc_s=[1,1,DAY],
                                index=[1,1,2],same_day=[1,0,0],n_prefixes=[1,2,2],
                                b=[2,2,2],s=[0,10,6],change=[-2,8,4]))
        scores=phase_table(frame,{"day":np.ones((2,1))})
        self.assertAlmostEqual(scores.loc["all","difference"],2)
        self.assertAlmostEqual(scores.loc["arrival_date","difference"],3)
        self.assertAlmostEqual(scores.loc["arrival_date","contribution"],1)
        self.assertAlmostEqual(scores.loc["later","contribution"],1)
        self.assertAlmostEqual(scores.loc["later","difference"],4)

    def test_short_group_boundary(self):
        z=nested_masks(np.array([DAY-1,DAY,DAY+1,60]),np.array([False,False,False,True]))
        np.testing.assert_array_equal(z["overnight_short"],[True,False,False,False])
        np.testing.assert_array_equal(z["under_24h"],z["same"]|z["overnight_short"])
        with self.assertRaises(ValueError):
            nested_masks(np.array([DAY]),np.array([True]))

    def test_pairing_and_signs(self):
        c=compare(np.array([4.,1.]),np.array([1.,6.]),np.array([True,False]))
        self.assertEqual((c["T"],c["T_S"],c["T_X"]),(1.,-3.,5.))
        with self.assertRaises(ValueError):
            compare(np.array([1.]),np.array([3.]),np.array([False]))

    def test_rolling_is_based_on_start(self):
        s=np.array([0,5,8,10,23,24])*DAY
        f=np.array([1,10,13,11,30,26])*DAY
        runs=list(windows(s,f,52*DAY))
        self.assertEqual(len(runs),5)
        self.assertEqual(runs[0][:2],(10*DAY,24*DAY))
        np.testing.assert_array_equal(runs[0][2],[True,False,False,False,False,False])
        np.testing.assert_array_equal(runs[0][3],[False,False,False,True,True,False])
        self.assertEqual(sum(r[3][4] for r in runs),1)

    def test_median_backoff_and_order_weights(self):
        z=pd.DataFrame(dict(index=[1,1,1],hour=[2,2,4],weekday=[0,1,3],
                            elapsed_bin=[0,0,0],target=[1.,9.,30.],weight=[1.,.25,.25]))
        test=pd.DataFrame(dict(index=[1,1,2],hour=[2,4,0],weekday=[0,3,4],elapsed_bin=[0,0,1]))
        weighted=dict(baseline_series(z,test,True,2))
        plain=dict(baseline_series(z,test,False,2))
        np.testing.assert_allclose(weighted["index"],[1,1,1])
        np.testing.assert_allclose(plain["index_elapsed_bin_hour_weekday"],[5,9,9])


if __name__=="__main__":
    unittest.main()
