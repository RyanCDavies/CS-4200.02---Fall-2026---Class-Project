import tempfile
import unittest
from datetime import date
from unittest.mock import Mock, patch
from app import load_news
from engine import Sentiment
from news_source import download_news


class NewsTests(unittest.TestCase):
    def test_clean_cache_and_sentiment_connection(self):
        provider = Mock()
        item = {'content':{'title':'<b>Strong</b>  sales &amp; growth\nreported','pubDate':'2024-12-30T12:00:00Z','provider':{'displayName':'Source'},'canonicalUrl':{'url':'https://example.com/story'}}}
        provider.Ticker.return_value.get_news.return_value = [item,item,{'content':{'title':'Missing date'}}]
        with tempfile.TemporaryDirectory() as folder, patch.dict('sys.modules',{'yfinance':provider}):
            path,rows,cached,notices = download_news('AAPL',cache_dir=folder)
            self.assertFalse(cached); self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]['headline'],'Strong sales & growth reported')
            self.assertTrue(notices)
            news = load_news(path,['AAPL'])
            caller = Mock(return_value={'sentiment':.75,'reason':'Strong sales'})
            self.assertEqual(Sentiment(news,True,caller).score({'symbol':'AAPL','day':date(2024,12,31)})[0],.75)
            self.assertIn('Strong sales & growth reported',caller.call_args.args[0])
            self.assertEqual(Sentiment(news,True,caller).score({'symbol':'AAPL','day':date(2024,12,30)})[0],0)
            provider.Ticker.reset_mock()
            self.assertTrue(download_news('AAPL',cache_dir=folder)[2])
            provider.Ticker.assert_not_called()
            original = path.read_bytes()
            provider.Ticker.return_value.get_news.side_effect = RuntimeError('network down')
            with self.assertRaises(RuntimeError): download_news('AAPL',refresh=True,cache_dir=folder)
            self.assertEqual(path.read_bytes(),original)

    def test_empty_response_does_not_create_cache(self):
        provider = Mock(); provider.Ticker.return_value.get_news.return_value = []
        with tempfile.TemporaryDirectory() as folder, patch.dict('sys.modules',{'yfinance':provider}):
            with self.assertRaises(ValueError): download_news('AAPL',cache_dir=folder)


if __name__=='__main__': unittest.main()
