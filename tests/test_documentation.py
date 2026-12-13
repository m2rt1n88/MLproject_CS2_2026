import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.reporting import documentation as docs


class DocumentationTests(unittest.TestCase):
    def test_report_moves_but_csv_image_and_model_links_keep_their_targets(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root/'reports/demo/README.md'
            companion = root/'ai_docs/reports/demo/details.md'
            companion.parent.mkdir(parents=True)
            companion.write_text('details', encoding='utf8')
            with patch.object(docs, 'ROOT', root), patch.object(docs, 'DOCS', root/'ai_docs'):
                target = docs.write_document(source,
                    '[CSV](metrics.csv) ![plot](../figures/a.png) '
                    '[details](details.md#results) [top](#top) '
                    '[remote](https://example.org/a.md) [root](../../README.md)')
            self.assertFalse(source.exists())
            self.assertEqual(target, root/'ai_docs/reports/demo/README.md')
            text = target.read_text(encoding='utf8')
            self.assertIn('(../../../reports/demo/metrics.csv)', text)
            self.assertIn('(../../../reports/figures/a.png)', text)
            self.assertIn('(details.md#results)', text)
            self.assertIn('(../../../README.md)', text)
            self.assertIn('(#top)', text)
            self.assertIn('(https://example.org/a.md)', text)

    def test_existing_central_document_and_external_output_are_not_nested(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)/'project'
            with patch.object(docs, 'ROOT', root), patch.object(docs, 'DOCS', root/'ai_docs'):
                for path in [root/'ai_docs/report.md', root/'README.md', Path(folder)/'report.md']:
                    self.assertEqual(docs.document_path(path), path)


if __name__ == '__main__':
    unittest.main()
