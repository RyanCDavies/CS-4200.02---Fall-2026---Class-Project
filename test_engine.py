import unittest
from datetime import date, timedelta
from unittest.mock import Mock
import numpy as np
from app import Bar, Headline
from engine import dataset, split, Sentiment, Network, plan


class EngineTests(unittest.TestCase):
    def test_features_do_not_use_decision_price_and_embargo(self):
        bars = [Bar(date(2020,1,1)+timedelta(days=i),'X',100+i,1000) for i in range(300)]
        rows = dataset(bars)
        before = rows[0]['x'][:]
        bars[50].close = 900
        self.assertEqual(before,dataset(bars)[0]['x'])
        tr,va,te = split(rows,date(2020,5,1),date(2020,7,1))
        self.assertLess(max(r['label_end'] for r in tr),min(r['day'] for r in va))
        self.assertLess(max(r['label_end'] for r in va),min(r['day'] for r in te))

    def test_news_cutoff_offline_failure_and_clamp(self):
        day = date(2024,1,10)
        news = [Headline(day-timedelta(days=1),'X','past'),Headline(day,'X','future')]
        caller = Mock(return_value={'sentiment':3,'reason':'positive'})
        row = {'day':day,'symbol':'X'}
        self.assertEqual(Sentiment(news,False,caller).score(row),(0.,'offline'))
        caller.assert_not_called()
        self.assertEqual(Sentiment(news,True,caller).score(row)[0],1)
        self.assertNotIn('future',caller.call_args.args[0])
        caller.side_effect = ValueError('bad JSON')
        self.assertEqual(Sentiment(news,True,caller).score(row)[0],0)

    def test_planner_cash_and_noop(self):
        trades,cash = plan({'A':10},{'B':9},{'A':10,'B':10},0,5)
        self.assertEqual([t['action'] for t in trades],['SELL','BUY'])
        self.assertEqual(cash,0)
        self.assertTrue(all(t['cash']>=0 for t in trades))
        self.assertEqual(plan({'A':2},{'A':2},{'A':10},0,5),([],0))
        with self.assertRaises(ValueError): plan({}, {'B':10}, {'B':10}, 100,5)

    def test_early_stopping_restores_best(self):
        x = np.ones((40,7)); y=np.zeros(40)
        model=Network([4],.01,50,early_stopping=True); losses=[]
        model.fit(x,y,x,y,lambda ep,a,b:losses.append(b))
        self.assertAlmostEqual(np.mean(model.predict(x)**2),losses[model.best_epoch-1])

    def test_requested_epochs_are_exact_without_early_stopping(self):
        x = np.ones((12,7)); y = np.zeros(12)
        model = Network([4], .001, 35)
        # Constant validation prediction forces a plateau to test the stopping switch.
        with unittest.mock.patch.object(model, 'predict', return_value=y):
            epochs = []
            model.fit(x,y,x,y,lambda ep,a,b: epochs.append(ep))
        self.assertEqual(epochs,list(range(1,36)))
        self.assertEqual(model.epochs_completed,35)
        model = Network([4], .001, 35, early_stopping=True)
        with unittest.mock.patch.object(model, 'predict', return_value=y):
            model.fit(x,y,x,y,lambda *args: None)
        self.assertEqual(model.epochs_completed,11)
        self.assertEqual(model.best_epoch,1)


if __name__=='__main__': unittest.main()
