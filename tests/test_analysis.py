"""Small constructed inputs for protocol properties. No fitted estimates here."""
import unittest
import numpy as np
import pandas as pd

from estimate import date_draws, effects, boundary_profile
from warehouse import DAY, Design, historical_median, partitions, prepare, same_day


def trace(*rows):
    return prepare(pd.DataFrame(rows,columns=["order","activity","time"]))


class Protocol(unittest.TestCase):
    def test_calendar_exact_boundary(self):
        self.assertFalse(same_day(86200,86400))
        self.assertTrue(same_day(86400,86401))
        self.assertTrue(same_day(86200,86600,6))
        self.assertFalse(same_day(6*3600-1,6*3600,6))
        for hour in range(24):
            self.assertFalse(same_day(3500,3500+DAY,hour))
            self.assertFalse(same_day(4800,4800+2*DAY+3,hour))

    def test_pool_is_not_mean_of_hourly_maes(self):
        s=np.array([0,5*3600,10,1])
        f=s+np.array([6,18,24,48])*3600
        a=np.array([10.,70.,100.,200.])
        p=boundary_profile(s,f,a)
        self.assertAlmostEqual(p.continuous_mae.iloc[0],25.)
        self.assertAlmostEqual(p.continuous_coverage_pct.iloc[0],25.)
        self.assertNotAlmostEqual(p.mae.mean(),25.)
        self.assertTrue(p.mae.isna().any())
        self.assertTrue(p.loc[p.n==0,"delta"].isna().all())

    def test_order_of_tied_events_and_end(self):
        rows=[("o","a","2024-06-02 23:30:00+00:00"),
              ("o","a","2024-06-02 23:30:00+00:00"),
              ("o","b","2024-06-02 23:30:00+00:00"),
              ("o","c","2024-06-03 00:01:00+00:00"),
              ("o","d","2024-06-03 00:01:30+00:00"),
              ("o","terminal","2024-06-03 00:01:30+00:00")]
        q,x,c,z,info=trace(*rows)
        result=trace(*reversed(rows))
        for i,frame in enumerate([q,x,c,z]):
            pd.testing.assert_frame_equal(frame,result[i])
        self.assertFalse(q.same.iloc[0])
        self.assertEqual(info["duplicate_event_triples_beyond_first"],1)
        self.assertEqual(c.columns.tolist(),["a","b","c"])
        self.assertEqual(c.to_numpy().tolist(),[[2,1,0],[0,0,1]])
        self.assertEqual(z.iloc[1].tolist(),[2,1,1])
        self.assertEqual(x.target.tolist(),[31.5,.5])
        self.assertEqual(x.gap.tolist(),[0,31])
        self.assertEqual(x.weekday.tolist(),[6,0])
        self.assertEqual(x.hour.tolist(),[23,0])

    def test_full_order_exclusion_and_missing_label(self):
        d="2024-07-01 "
        q,x,c,z,info=trace(("1","","bad"),("1","ok",d+"03:30"),("1","ok",d+"04:30"),
                            ("2","a",d+"03:30"),("2","b",d+"03:30"),
                            ("3","",d+"03:10"),("3","stop",d+"03:20"),("","",d+"01:30"))
        self.assertEqual(info["unassigned_events"],1)
        self.assertEqual(info["bad_time_orders"],1)
        self.assertEqual(info["one_time_orders"],1)
        self.assertEqual(q.index.tolist(),["3"])
        self.assertEqual(c.columns.tolist(),["__MISSING__"])
        self.assertEqual(x.target.tolist(),[10.])

    def test_fitting_vocabulary_and_weights(self):
        d="2024-07-01 "
        q,x,c,z,_=trace(("a","foo",d+"09:00"),("a","foo",d+"10:00"),("a","end",d+"11:00"),
                        ("b","heldout",d+"10:00"),("b","stop",d+"12:00"))
        model=Design(q,x,c,z)
        a,b,names=model.features(np.array([0,1]),np.array([2]))
        self.assertNotIn("now_heldout",names)
        self.assertEqual(b[0,names.index("now_UNKNOWN")],1.)
        self.assertEqual(a[1,names.index("cum_foo")],2.)
        self.assertEqual(model.weights.tolist(),[.5,.5,1.])
        self.assertEqual(set(names),{"index","elapsed","gap","hour","weekday",
                                    "now_foo","cum_foo","now_UNKNOWN","cum_UNKNOWN"})

    def test_future_changes_label_not_features(self):
        def features(t):
            d="2024-07-01 "
            q,x,c,z,_=trace(("a","foo",d+"09:00"),("a","last",d+t))
            return Design(q,x,c,z)
        a,b=features("10:00"),features("17:00")
        self.assertNotEqual(a.y[0],b.y[0])
        for name in ("core","counts","cum"):
            np.testing.assert_array_equal(getattr(a,name),getattr(b,name))

    def test_dates_and_open_cases(self):
        s=np.arange(20)*DAY
        f=s+180
        f[10]=s[11]
        f[12]=s[13]
        q=pd.DataFrame(dict(start=s,finish=f))
        v,u,p=partitions(q)
        self.assertEqual((v,u),(11*DAY,13*DAY))
        self.assertTrue(p["open_validation"][10])
        self.assertTrue(p["final_train"][10])
        self.assertTrue(p["validation"][11])
        self.assertTrue(p["open_test"][12])
        self.assertFalse(p["final_train"][12])
        self.assertTrue(p["test"][13])

    def test_no_validation_guard(self):
        s=np.arange(10)*DAY
        f=s+180
        f[5]=s[6]
        with self.assertRaisesRegex(ValueError,"partition is empty"):
            partitions(pd.DataFrame(dict(start=s,finish=f)))

    def test_median_fallback(self):
        idx=[1,1,1,2,2,3]
        y=[1,5,9,10,12,100]
        self.assertEqual(historical_median(idx,y,[1,2,3,6],2).tolist(),[5,11,11,11])
        self.assertEqual(historical_median(idx,y,[1,3],30).tolist(),[5,5])

    def test_signs_and_interaction(self):
        r=effects(dict(BB=10,BS=6,SB=12,SS=4,BX=14,SX=20))
        self.assertEqual(r,dict(E=-4,T=2,D=-6,I=-4,T_S=-2,T_X=6))

    def test_paired_date_multiplicity(self):
        for block in (1,7):
            w=date_draws(37,2000,12,block)
            self.assertTrue(np.all(w.sum(axis=1)==37))
            np.testing.assert_array_equal(w,date_draws(37,2000,12,block))
            rng=np.random.default_rng(12)
            starts=rng.integers(0,37,(37+block-1)//block)
            sequence=[(x+j)%37 for x in starts for j in range(block)][:37]
            np.testing.assert_array_equal(w[0],np.bincount(sequence,minlength=37))
            self.assertGreater(w.max(),1)


if __name__=="__main__":
    unittest.main()
