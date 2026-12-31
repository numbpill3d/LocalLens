import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import app


class Tests(unittest.TestCase):
    def test_fit(self):
        h = dict(ram=8, vram=0)
        rows = app.estimates(h, 2048)
        self.assertEqual(rows[0]['mode'], 'CPU')
        self.assertEqual(rows[-1]['speed'], 0)
        self.assertLess(rows[0]['memory'], rows[3]['memory'])
        self.assertLess(rows[0]['memory'], app.estimates(h, 8192)[0]['memory'])
        self.assertEqual(app.estimates(dict(h, vram=8), 2048)[0]['mode'], 'GPU')

    def test_timing_and_import(self):
        tags = dict(models=[dict(name="tiny"), dict(name="x:cloud")])
        with patch.object(app, "ollama", side_effect=[
            tags, dict(eval_count=100, eval_duration=2_000_000_000), tags
        ]):
            row = app.benchmark("tiny", 4096)
            self.assertEqual(row["speed"], 50)
            with self.assertRaises(ValueError):
                app.benchmark("x:cloud", 4096)
        with tempfile.TemporaryDirectory() as root, patch.object(
            app, 'DB', Path(root)/'test.db'
        ), patch.object(app, 'SHARE', root):
            Path(root, "locallens-test.json").write_text(app.json.dumps(row))
            self.assertTrue(app.sync()[0]['imported'])
            self.assertEqual(len(app.sync()), 1)
            with self.assertRaises(ValueError):
                app.database(dict(row, speed=-1), True)
