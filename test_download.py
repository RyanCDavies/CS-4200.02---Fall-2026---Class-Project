import tempfile
import unittest
from datetime import datetime, timedelta
from unittest.mock import Mock, patch
import app


class Frame:
    empty = False

    def iterrows(self):
        for i in range(100):
            yield datetime(2024, 1, 1) + timedelta(days=i), {'Close': 100 + i, 'Volume': 1000}


class DownloadTests(unittest.TestCase):
    def test_download_cache_and_features(self):
        provider = Mock()
        provider.download.return_value = Frame()
        with tempfile.TemporaryDirectory() as folder, patch.dict('sys.modules', {'yfinance': provider}):
            path, rows, cached = app.download_prices('MSFT, AAPL AAPL', '2024-01-01', '2025-01-01', cache_dir=folder)
            self.assertFalse(cached)
            self.assertEqual(len(rows), 200)
            self.assertEqual(len(app.build_dataset(app.load_prices(path))), 60)
            self.assertTrue(provider.download.call_args.kwargs['auto_adjust'])
            provider.download.reset_mock()
            self.assertTrue(app.download_prices('AAPL MSFT', '2024-01-01', '2025-01-01', cache_dir=folder)[2])
            provider.download.assert_not_called()
            original = path.read_bytes()
            provider.download.return_value = None
            with self.assertRaises(ValueError):
                app.download_prices('AAPL MSFT', '2024-01-01', '2025-01-01', True, folder)
            self.assertEqual(path.read_bytes(), original)

    def test_invalid_inputs_and_missing_news(self):
        for tickers, start, end in [('', '2024-01-01', '2025-01-01'), ('AAPL', '2025-01-01', '2024-01-01')]:
            with self.assertRaises(ValueError):
                app.download_prices(tickers, start, end)
        self.assertEqual(app.load_news('', ['AAPL']), [])


if __name__ == '__main__':
    unittest.main()
