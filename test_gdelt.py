import csv
import tempfile
import zipfile
from pathlib import Path
from unittest import TestCase

from gdelt_source import download_news, import_news


class GdeltImportTests(TestCase):
    def test_imports_gkg_zip_and_matches_company_alias(self):
        fields = ['20230403120000-1', '20230403120000', '1', 'example.com',
                  'https://example.com/apple-earnings', '', '', '', '', '', '', '',
                  'Apple Inc.', '', '', '', '', '', '', '', '', '', '', '',
                  '<PAGE_TITLE>Apple earnings beat expectations</PAGE_TITLE>']
        self.assertEqual(len(fields), 25)
        with tempfile.TemporaryDirectory() as folder:
            archive = Path(folder) / '20230403.gkg.csv.zip'
            with zipfile.ZipFile(archive, 'w') as handle:
                handle.writestr('20230403120000.gkg.csv', '\t'.join(fields) + '\n')
            _, rows, _, _ = import_news(archive, 'AAPL', '2023-01-01', '2023-12-31', {'AAPL': ['Apple']}, folder)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['symbol'], 'AAPL')
        self.assertEqual(rows[0]['headline'], 'Apple earnings beat expectations')

    def test_rejects_article_outside_requested_range(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'articles.csv'
            path.write_text('date,symbol,headline\n2022-12-31,AAPL,Old article\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                import_news(path, 'AAPL', '2023-01-01', '2023-12-31', cache_dir=folder)

    def test_automatic_download_uses_cached_daily_archive(self):
        fields = ['20230403120000-1', '20230403120000', '1', 'example.com',
                  'https://example.com/apple-earnings', '', '', '', '', '', '', '',
                  'Apple Inc.', '', '', '', '', '', '', '', '', '', '', '',
                  '<PAGE_TITLE>Apple earnings beat expectations</PAGE_TITLE>']
        with tempfile.TemporaryDirectory() as folder:
            archive = Path(folder) / '20230403.gkg.csv.zip'
            with zipfile.ZipFile(archive, 'w') as handle:
                handle.writestr('20230403.gkg.csv', '\t'.join(fields) + '\n')
            _, rows, cached, notices = download_news('AAPL', '2023-04-03', '2023-04-04', aliases={'AAPL': ['Apple']}, cache_dir=folder)
        self.assertTrue(cached)
        self.assertEqual(rows[0]['symbol'], 'AAPL')
        self.assertTrue(any('reused' in notice for notice in notices))
