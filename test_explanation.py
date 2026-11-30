import unittest
from unittest.mock import Mock
from explanation import explain, approved_explanations


class ExplanationTests(unittest.TestCase):
    def setUp(self):
        self.facts=dict(trades=[dict(action='BUY',symbol='AAPL',shares=10),dict(action='BUY',symbol='AAPL',shares=1)],total_fee=9.9,remaining_cash=50,achieved={'AAPL':11},target={'AAPL':12})

    def test_rejects_contradictions_and_changed_numbers(self):
        correct=approved_explanations(self.facts)[1]
        for response in ['No trades were made. '+correct,correct.replace('Buy','Sell'),correct.replace('11 shares','12 shares'),correct.replace('$50.00','$500.00'),correct+' Returns are guaranteed.', '', None]:
            result,_,audit=explain(self.facts,True,Mock(return_value={'explanation':response}))
            self.assertEqual(audit['mode'],'template_fallback')
            self.assertEqual(result,correct)

    def test_accepts_only_fact_checked_wording(self):
        for correct in approved_explanations(self.facts):
            result,_,audit=explain(self.facts,True,Mock(return_value={'explanation':correct.replace(' ','\n')}))
            self.assertEqual(result,correct)
            self.assertEqual(audit['mode'],'validated_qwen')

    def test_zero_trades_tolerance_and_failure(self):
        self.facts.update(trades=[],total_fee=0,achieved={'AAPL':10})
        result,_,audit=explain(self.facts,True,Mock(side_effect=TimeoutError('timeout')))
        self.assertIn('requires no trades',result)
        self.assertIn('AAPL: 10 shares',result)
        self.assertNotIn('12 shares',result)
        self.assertEqual(audit['mode'],'template_fallback')
        caller=Mock(); explain(self.facts,False,caller); caller.assert_not_called()

    def test_sell_and_buy_same_symbol_are_not_netted(self):
        self.facts['trades']=[dict(action='BUY',symbol='AAPL',shares=100),dict(action='SELL',symbol='AAPL',shares=1)]
        result=approved_explanations(self.facts)[0]
        self.assertIn('Buy 100 shares',result); self.assertIn('Sell 1 shares',result)

if __name__=='__main__': unittest.main()
