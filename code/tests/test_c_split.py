"""The test split is opt-in: guards on c_generate / c_evaluate / compare_utility_dev CLIs."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def run(*args):
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True,
                          env={'PYTHONPATH': str(ROOT / 'code'), 'PATH': '/usr/bin:/bin'})


class SplitGuardTests(unittest.TestCase):
    def test_generate_test_requires_final_flag(self):
        r = run('code/c_generate.py', '--condition', 'question-only', '--split', 'test',
                '--out-dir', '/nonexistent/out', '--prepare-only')
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('--final-test', r.stderr)

    def test_generate_test_refuses_subsets(self):
        r = run('code/c_generate.py', '--condition', 'question-only', '--split', 'test', '--final-test',
                '--limit', '3', '--out-dir', '/nonexistent/out', '--prepare-only')
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('every question', r.stderr)

    def test_generate_final_flag_only_for_test(self):
        r = run('code/c_generate.py', '--condition', 'question-only', '--final-test',
                '--out-dir', '/nonexistent/out', '--prepare-only')
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('only to --split test', r.stderr)

    def test_evaluate_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            pred = Path(tmp) / 'p.jsonl'
            pred.write_text('')
            test_gold = Path(tmp) / 'qasper-test-v0.3.json'
            test_gold.write_text('{}')
            dev_gold = Path(tmp) / 'qasper-dev-v0.3.json'
            dev_gold.write_text('{}')
            base = ['code/c_evaluate.py', '--predictions', str(pred), '--condition', 'x', '--out-dir', tmp]
            r = run(*base, '--gold', str(test_gold))
            self.assertIn('does not evaluate the held-out test set', r.stderr)
            r = run(*base, '--gold', str(test_gold), '--split', 'test')
            self.assertIn('requires --final-test', r.stderr)
            r = run(*base, '--gold', str(dev_gold), '--split', 'test', '--final-test')
            self.assertIn('test gold file', r.stderr)
            r = run(*base, '--gold', str(test_gold), '--split', 'test', '--final-test', '--allow-missing')
            self.assertIn('--allow-missing is refused', r.stderr)

    def test_compare_rejects_split_mismatch(self):
        sys.path.insert(0, str(ROOT / 'scripts'))
        import compare_utility_dev
        with tempfile.TemporaryDirectory() as tmp:
            for name in ('human', 'utility'):
                (Path(tmp) / name).mkdir()
                (Path(tmp) / name / 'run.json').write_text(json.dumps(
                    {'split': 'dev', 'status': 'complete', 'completed_questions': 1005}))
            with self.assertRaisesRegex(ValueError, 'not test'):
                compare_utility_dev.compare(Path(tmp), split='test')


if __name__ == '__main__':
    unittest.main()
