import json
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from c_evaluate import evaluate_predictions
from c_prompt import PROMPT_SHA256, build_input, normalize_answer
from c_runtime import commit_record, file_hash


def annotation(answer=None, spans=None, free='', evidence=None, unanswerable=False):
    return {'answer': {'unanswerable': unanswerable, 'extractive_spans': spans or [],
        'free_form_answer': free, 'yes_no': answer, 'evidence': evidence or []}}


class CharTokenizer:
    """Deterministic tokenizer double, used only for the evidence budget boundary."""
    def encode(self, text, **kwargs):
        return list(text)

    def decode(self, ids, **kwargs):
        return ''.join(ids)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.raw = {'p': {'qas': [
            {'question_id': 'q1', 'answers': [annotation(spans=['red fox'], evidence=['p0']),
                                           annotation(free='red', evidence=['FLOAT SELECTED: caption'])]},
            {'question_id': 'q2', 'answers': [annotation(answer=True, evidence=['p1'])]},
            {'question_id': 'q3', 'answers': [annotation(answer=False, evidence=['p2'])]},
            {'question_id': 'q4', 'answers': [annotation(unanswerable=True)]},
        ]}}
        self.rows = [
            {'question_id': 'q1', 'predicted_answer': 'red fox', 'predicted_evidence': ['FLOAT SELECTED: caption']},
            {'question_id': 'q2', 'predicted_answer': 'Yes', 'predicted_evidence': ['p1']},
            {'question_id': 'q3', 'predicted_answer': 'No', 'predicted_evidence': ['p2']},
            {'question_id': 'q4', 'predicted_answer': 'Unanswerable', 'predicted_evidence': []},
        ]

    def test_independent_evidence_reference_and_all_answer_types(self):
        result, scores = evaluate_predictions(self.raw, self.rows, 'unit')
        self.assertEqual(result['Answer F1'], 1)
        self.assertEqual(result['Evidence F1'], 1)
        self.assertEqual(scores[0]['answer_type'], 'extractive')

    def test_missing_is_error_or_zero_in_official_denominator(self):
        with self.assertRaisesRegex(ValueError, 'missing'):
            evaluate_predictions(self.raw, self.rows[:-1], 'unit')
        result, scores = evaluate_predictions(self.raw, self.rows[:-1], 'unit', allow_missing=True)
        self.assertEqual(result['Answer F1'], .75)
        self.assertEqual(scores[-1]['answer_type'], None)
        self.assertEqual(result['Missing predictions'], 1)

    def test_ties_use_first_reference(self):
        self.rows[0]['predicted_answer'] = 'unrelated'
        _, scores = evaluate_predictions(self.raw, self.rows, 'unit')
        self.assertEqual(scores[0]['answer_type'], 'extractive')

    def test_reject_duplicate_unknown_and_invalid_evidence(self):
        for rows in [self.rows + [self.rows[0]],
                     self.rows + [dict(self.rows[0], question_id='unknown')],
                     [dict(self.rows[0], predicted_evidence='caption')] + self.rows[1:]]:
            with self.assertRaises(ValueError):
                evaluate_predictions(self.raw, rows, 'unit')

    def test_summary_csv_and_comparability_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gold = root / 'gold_dev.json'
            gold.write_text(json.dumps(self.raw))
            run_dirs = []
            for condition in ['question-only', 'human']:
                run = root / condition
                run.mkdir()
                prepared = [{'question_id': r['question_id'], 'predicted_evidence': r['predicted_evidence']} for r in self.rows]
                (run / 'inputs_dev.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in prepared))
                with (run / 'records_dev.jsonl').open('w') as journal:
                    for row in self.rows:
                        commit_record(journal, {'question_id': row['question_id'], 'prediction': row,
                                               'trace': {'question_id': row['question_id']}})
                manifest = {'schema_version': 2, 'status': 'complete', 'is_subset': False, 'split': 'dev',
                    'condition': condition, 'num_questions': len(self.rows),
                    'comparison_signature': {'model': 'test-model', 'prompt_sha256': 'same',
                        'data_sha256': {'qasper-dev-v0.3.json': file_hash(gold)},
                        'environment': {'gpu_name': None}},
                    'inputs_file_sha256': file_hash(run / 'inputs_dev.jsonl'),
                    'generation_wall_seconds': 5, 'model_load_seconds': 1}
                (run / 'run.json').write_text(json.dumps(manifest))
                run_dirs.append(run)
            script = Path(__file__).resolve().parents[1] / 'c_summarize.py'
            command = [sys.executable, str(script), '--runs', *map(str, run_dirs),
                       '--gold', str(gold), '--output', str(root / 'summary.csv')]
            subprocess.run(command, check=True, capture_output=True, text=True)
            with (root / 'summary.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(float(rows[0]['answer_f1_percent']), 100)
            self.assertEqual(rows[0]['evidence_f1_percent'], '')
            self.assertEqual(float(rows[1]['evidence_f1_percent']), 100)
            manifest['comparison_signature']['prompt_sha256'] = 'changed'
            (run_dirs[-1] / 'run.json').write_text(json.dumps(manifest))
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Runs differ', result.stderr)


class InputTests(unittest.TestCase):
    def setUp(self):
        self.paper = {'title': 'Title', 'abstract': 'Summary', 'candidates': [
            {'id': 'p::p0', 'type': 'paragraph', 'order': 0, 'section': 'Intro', 'text': 'first', 'eval_string': 'first'},
            {'id': 'p::p1', 'type': 'paragraph', 'order': 1, 'section': 'Results', 'text': 'second', 'eval_string': 'second'},
            {'id': 'p::c0', 'type': 'caption', 'order': 2, 'section': '', 'text': 'caption', 'eval_string': 'FLOAT SELECTED: caption'},
        ]}
        self.q = {'paper_id': 'p', 'question_id': 'q', 'question': 'Why?', 'references': []}
        self.selection = {'paper_id': 'p', 'question_id': 'q', 'ranked_ids': ['p::c0', 'p::p1', 'p::p0']}
        self.tok = CharTokenizer()

    def test_rank_then_document_order_and_float_eval_string(self):
        result = build_input(self.q, self.paper, 'human', self.tok, self.selection)
        self.assertEqual(result['candidate_ids'], ['p::p0', 'p::p1', 'p::c0'])
        self.assertEqual(result['predicted_evidence'][-1], 'FLOAT SELECTED: caption')
        self.assertIn('Intro: first', result['messages'][1]['content'])

    def test_question_only_has_no_gold_or_paper_content(self):
        result = build_input(self.q, self.paper, 'question-only', self.tok)
        self.assertEqual(result['predicted_evidence'], [])
        self.assertEqual(result['evidence_tokens'], 0)
        self.assertNotIn('Summary', result['messages'][1]['content'])

    def test_oracle_first_eligible_and_no_eligible(self):
        empty = build_input(self.q, self.paper, 'oracle', self.tok)
        self.assertEqual(empty['candidate_ids'], [])
        self.q['references'] = [{'eligible': False, 'evidence_ids': ['p::p1']},
                                {'eligible': True, 'evidence_ids': ['p::c0', 'p::p0']}]
        result = build_input(self.q, self.paper, 'oracle', self.tok)
        self.assertEqual(result['candidate_ids'], ['p::p0', 'p::c0'])

    def test_fulltext_budget_does_not_claim_predicted_evidence(self):
        self.paper['abstract'] = 'x' * 20000
        for condition, budget in [('full4k', 4096), ('full16k', 16384)]:
            result = build_input(self.q, self.paper, condition, self.tok)
            self.assertEqual(result['evidence_tokens'], budget)
            self.assertTrue(result['evidence_truncated'])
            self.assertEqual(result['predicted_evidence'], [])

    def test_invalid_or_cross_paper_selection_fails(self):
        for key, value in [('paper_id', 'another-paper'), ('ranked_ids', ['p::p0', 'p::p0', 'p::p1']),
                           ('ranked_ids', ['p::p0', 'p::p1', 'bad-id'])]:
            with self.assertRaises(ValueError):
                build_input(self.q, self.paper, 'human', self.tok, dict(self.selection, **{key: value}))

    def test_retrieval_k_slices_rank_without_changing_the_prompt(self):
        self.assertEqual(PROMPT_SHA256, 'f2df78c04d878e9be7f319766a29f312a44845ddce9d1cf75a8aab5980ea4d17')
        default = build_input(self.q, self.paper, 'human', self.tok, self.selection)
        self.assertNotIn('retrieval_k', default)
        one = build_input(self.q, self.paper, 'human', self.tok, self.selection, k=1)
        self.assertEqual(one['candidate_ids'], ['p::c0'])
        self.assertEqual(one['retrieval_k'], 1)
        extra = []
        for index in range(4):
            extra.append({'id': f'p::x{index}', 'type': 'paragraph', 'order': 10 + index,
                          'section': 'More', 'text': f'extra {index}', 'eval_string': f'extra {index}'})
        paper = dict(self.paper, candidates=self.paper['candidates'] + extra)
        ranked = self.selection['ranked_ids'] + [c['id'] for c in extra]
        five = build_input(self.q, paper, 'bm25', self.tok, dict(self.selection, ranked_ids=ranked), k=5)
        self.assertEqual(len(five['candidate_ids']), 5)
        self.assertEqual(five['retrieval_k'], 5)
        with self.assertRaises(ValueError):
            build_input(self.q, paper, 'human', self.tok, self.selection, k=5)
        with self.assertRaises(ValueError):
            build_input(self.q, self.paper, 'full4k', self.tok, k=1)
        with self.assertRaises(ValueError):
            build_input(self.q, self.paper, 'human', self.tok, self.selection, k=2)

    def test_normalization_does_not_destroy_non_boolean_answers(self):
        self.assertEqual(normalize_answer(' yes.\n'), 'Yes')
        self.assertEqual(normalize_answer('NO'), 'No')
        self.assertEqual(normalize_answer('Unanswerable.'), 'Unanswerable')
        self.assertEqual(normalize_answer('No improvement was observed.'), 'No improvement was observed.')


if __name__ == '__main__':
    unittest.main()
