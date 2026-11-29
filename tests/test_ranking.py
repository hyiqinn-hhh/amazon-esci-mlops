import unittest
import numpy as np
import pandas as pd
from sklearn.metrics import ndcg_score
from src.evaluation.ranking import evaluate_predictions

class RankingTests(unittest.TestCase):
    def setUp(self):
        self.t = pd.DataFrame({"query_id":[1]*3,"product_id":["a","b","c"],"product_locale":["us"]*3,"esci_label":["E","S","I"]})
        self.p = self.t[["query_id","product_id","product_locale"]].assign(score=[3.,2.,1.])
    def test_perfect(self):
        self.assertAlmostEqual(evaluate_predictions(self.t,self.p)[0]["ndcg@10"],1.)
    def test_independent_reference(self):
        self.p["score"]=[1.,3.,2.]
        expected=ndcg_score(np.array([[1.,.1,0.]]),np.array([[1.,3.,2.]]),k=2)
        self.assertAlmostEqual(evaluate_predictions(self.t,self.p,k=2)[0]["ndcg@2"],expected)
    def test_ties_and_order(self):
        self.p["score"]=1.
        a=evaluate_predictions(self.t,self.p)[0]
        self.assertEqual(a,evaluate_predictions(self.t.iloc[::-1],self.p.iloc[::-1])[0])
        self.assertEqual(a["ndcg@10"],1.)
    def test_zero_idcg(self):
        self.t["esci_label"]="I"
        self.assertEqual(evaluate_predictions(self.t,self.p)[0]["ndcg@10"],0.)
    def test_macro_average(self):
        other=self.t.assign(query_id=2,esci_label="I")
        p2=self.p.assign(query_id=2)
        self.assertEqual(evaluate_predictions(pd.concat([self.t,other]),pd.concat([self.p,p2]))[0]["ndcg@10"],.5)
    def test_reject_incomplete_duplicate_nonfinite(self):
        for p in [self.p.iloc[:2],pd.concat([self.p,self.p.iloc[:1]]),self.p.assign(score=np.nan),self.p.assign(score=np.inf),self.p.assign(product_id=["x","b","c"])]:
            with self.assertRaises(ValueError): evaluate_predictions(self.t,p)
    def test_bad_labels(self):
        with self.assertRaises(ValueError): evaluate_predictions(self.t.assign(esci_label="X"),self.p)

if __name__ == "__main__": unittest.main()
