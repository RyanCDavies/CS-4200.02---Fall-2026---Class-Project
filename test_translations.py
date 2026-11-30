import unittest
import numpy as np
from a1_planner import plan, allocate
from a2_forest import Forest, train_tree, random, vote

class TranslationTests(unittest.TestCase):
    def test_custom_trade_quantities_are_used_for_allocation_and_planning(self):
        target=allocate(['ABC'],{}, {'ABC':1},100,0,1,lots=(10,))
        self.assertEqual(target['ABC']%10,0)
        trades,cash=plan({}, {'ABC':20},{'ABC':1},100,0,lots=(10,))
        self.assertEqual([(t['action'],t['shares']) for t in trades],[('BUY',10),('BUY',10)])
        self.assertEqual(cash,80)
        with self.assertRaises(ValueError):
            plan({}, {'ABC':15},{'ABC':1},100,0,lots=(10,))

    def test_overshoot_and_tolerance(self):
        trades,cash=plan({}, {'ABC':99},{'ABC':1},1000,5)
        self.assertEqual([(t['action'],t['shares']) for t in trades],[('BUY',100),('SELL',1)])
        self.assertEqual(cash,891)
        self.assertEqual(len(plan({}, {'ABC':105},{'ABC':1},1000,5,tolerance=5)[0]),1)

    def test_sell_only_and_lot_affordability(self):
        with self.assertRaises(ValueError): plan({'X':1},{'X':2},{'X':2},1000,5,{'X'})
        for cash in [0,100,1000]:
            target=allocate(['A','B'],{}, {'A':12.35,'B':43.21},cash,5,2)
            trades,left=plan({},target,{'A':12.35,'B':43.21},cash,5)
            self.assertGreaterEqual(left,0)
            self.assertTrue(all(t['shares'] in [1,10,100] and t['cash']>=0 for t in trades))

    def test_forest_learns_and_is_deterministic(self):
        x=np.tile(np.arange(50)[:,None],(1,6)); y=np.arange(50)>=25
        tree=train_tree(x,y,5,random())
        self.assertEqual([vote(tree,r) for r in x],y.tolist())
        a=Forest(5,5).fit(x,y); b=Forest(5,5).fit(x,y)
        np.testing.assert_array_equal(a.confidence(x),b.confidence(x))
        self.assertTrue(np.all(Forest(2,3).fit(x,np.zeros(50)).predict(x)==0))

if __name__=='__main__': unittest.main()
