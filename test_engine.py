import unittest
from datetime import date, timedelta
from unittest.mock import Mock
import numpy as np
from app import Bar, Headline
from engine import (dataset, split, Sentiment, Network, plan, parse_trade_quantities, sentiment_coverage,
                    tune_sentiment_weight, walk_forward_splits)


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

    def test_sentiment_weight_uses_validation_only_and_coverage_counts_scored_zeros(self):
        prediction = np.array([.01, -.02, .03, -.01])
        sentiment = np.array([1., -1., 1., -1.])
        actual = prediction + .1 * sentiment
        self.assertAlmostEqual(tune_sentiment_weight(prediction,sentiment,actual,.2),.1)
        rows = [
            {'x':[0]*6+[0.], 'sentiment_available':True},
            {'x':[0]*6+[.5], 'sentiment_available':True},
            {'x':[0]*6+[0.], 'sentiment_available':False},
        ]
        self.assertEqual(sentiment_coverage(rows),dict(rows=3,scored=2,nonzero=1,distinct=2))
        with self.assertRaises(ValueError):
            tune_sentiment_weight(prediction,sentiment,actual,-.1)

    def test_walk_forward_windows_are_disjoint_and_purge_labels(self):
        bars = [Bar(date(2020,1,1)+timedelta(days=i),'X',100+i,1000) for i in range(300)]
        rows = dataset(bars)
        folds, skipped = walk_forward_splits(rows,date(2020,5,1),date(2020,7,1))
        self.assertEqual(len(folds),3)
        self.assertFalse(skipped)
        test_days = []
        for _, _, val_end, test_end, (train, validation, test) in folds:
            self.assertTrue(all(row['label_end'] <= test_end for row in test))
            self.assertTrue(all(row['label_end'] <= val_end for row in validation))
            test_days.extend(row['day'] for row in test)
        self.assertEqual(len(test_days),len(set(test_days)))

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
        trades,cash = plan({'A':10},{'B':1},{'A':10,'B':10},0,5)
        self.assertEqual([t['action'] for t in trades],['SELL','BUY'])
        self.assertEqual(cash,80)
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

    def test_trade_quantities_parse_and_validate(self):
        self.assertEqual(parse_trade_quantities('1, 10,100,10'),(100,10,1))
        for value in ['', '1,,10', '1.5,10', '0,10', '-1,10']:
            with self.assertRaises(ValueError):
                parse_trade_quantities(value)


if __name__=='__main__': unittest.main()
