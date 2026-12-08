import unittest
import numpy as np
import pandas as pd
from src.features import sales_features, price_features, FEATURES, GROUPS
from src.metrics import regression_metrics, rmsse_scales, score
from src.eda import demand_types
from src.data import split_indices


class ForecastTests(unittest.TestCase):
    def test_feature_count(self):
        self.assertEqual(len(FEATURES),40)
        self.assertEqual(set(FEATURES),{f for fs in GROUPS.values() for f in fs})

    def test_no_future_sales_in_features(self):
        original=np.arange(150,dtype=float).reshape(1,-1)
        days=np.arange(100,128)
        updated=original.copy();updated[:,100:]=1_000_000
        a=sales_features(original,days);b=sales_features(updated,days)
        for key in a:
            np.testing.assert_allclose(a[key],b[key],equal_nan=True)
        self.assertEqual(a['lag_28'][0,0],72)
        self.assertEqual(a['roll_mean_28_lag_28'][0,0],np.mean(np.arange(45,73)))

    def test_weekly_price_gaps(self):
        p=np.array([[10,8,np.nan,7,7,7,7]],dtype=float)
        widx=np.repeat(np.arange(7),7)
        out=price_features(p,widx,np.array([7,8,14,21,42]))
        np.testing.assert_allclose(out['price_change_pct'][0],[-20,-20,np.nan,np.nan,0],atol=1e-5,equal_nan=True)
        np.testing.assert_allclose(out['days_since_price_change'][0],[0,1,np.nan,np.nan,np.nan],equal_nan=True)

    def test_metrics(self):
        y=np.array([0,2,4]);p=np.array([1,1,4]);m=regression_metrics(y,p)
        self.assertAlmostEqual(m['mae'],2/3);self.assertAlmostEqual(m['wape_pct'],100/3)
        self.assertEqual(m['bias'],0)
        self.assertTrue(np.isnan(regression_metrics([0,0],[1,1])['wape_pct']))

    def test_rmsse_scale(self):
        history=np.array([[0,0,2,4,2],[0,0,0,0,0]])
        scale=rmsse_scales(history)
        np.testing.assert_allclose(scale,[4,np.nan],equal_nan=True)
        m=score(np.array([[2,4],[0,0]]),np.array([[4,2],[0,1]]),scale)
        self.assertAlmostEqual(m['rmsse'],1);self.assertEqual(m['rmsse_series'],1)

    def test_demand_patterns(self):
        a=np.array([[0,1,1,1,1],[1,0,0,1,0],[0,0,0,0,0]])
        self.assertEqual(demand_types(a,5).demand_type.tolist(),['Smooth','Intermittent','No history'])

    def test_chronological_splits(self):
        cal=pd.DataFrame({'date':pd.date_range('2011-01-29','2016-04-24')})
        splits=split_indices(cal,180)
        self.assertEqual([len(v) for v in splits.values()],[180,28,28])
        self.assertLess(splits['validation'][-1]-28,splits['validation'][0])
        self.assertLess(splits['test'][-1]-28,splits['test'][0])

if __name__=='__main__':unittest.main()
