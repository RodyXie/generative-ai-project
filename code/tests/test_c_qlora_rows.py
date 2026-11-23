"""Training rows stay on the existing prompt and do not use BM25."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from c_prompt import PROMPT_SHA256, SYSTEM_PROMPT
from c_qlora_sft import order_sha256, resume_completed, training_order, training_rows


class ByteTokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(text.encode())

    def decode(self, ids, skip_special_tokens=False):
        return bytes(ids).decode()


def question(qid, answer, answer_type, eligible, evidence_ids):
    return {
        'question_id': qid,
        'paper_id': 'p',
        'question': 'What happened?',
        'references': [{
            'answer': answer, 'type': answer_type, 'eligible': eligible,
            'evidence_ids': evidence_ids,
        }],
    }


class QLoRARows(unittest.TestCase):
    def test_prompt_is_unchanged(self):
        self.assertEqual(
            PROMPT_SHA256,
            'f2df78c04d878e9be7f319766a29f312a44845ddce9d1cf75a8aab5980ea4d17')

    def test_gold_is_only_extractive_or_abstractive(self):
        paper = {'paper_id': 'p', 'title': 'Title', 'abstract': 'Abstract', 'candidates': [
            {'id': 'p::a', 'type': 'paragraph', 'order': 0, 'section': 'Intro', 'text': 'alpha', 'eval_string': 'alpha'},
        ]}
        papers = {'p': paper}
        questions = [
            question('e', 'span', 'extractive', True, ['p::a']),
            question('a', 'summary', 'abstractive', True, ['p::a']),
            question('b', 'Yes', 'boolean', True, ['p::a']),
            question('n', 'Unanswerable', 'none', False, []),
        ]
        rows, skipped = training_rows(papers, questions, ByteTokenizer())
        gold = [row['question_id'] for row in rows if row['context'] == 'gold']
        full = [row['question_id'] for row in rows if row['context'] == 'full4k']
        self.assertEqual(gold, ['e', 'a'])
        self.assertEqual(full, ['e', 'a', 'b', 'n'])
        self.assertEqual(skipped, 2)
        self.assertTrue(all(row['messages'][0]['content'] == SYSTEM_PROMPT for row in rows))
        self.assertTrue(all('alpha' in row['messages'][1]['content'] for row in rows if row['context'] == 'gold'))

    def test_resume_uses_the_same_order_and_a_finished_update(self):
        rows = [{'question_id': str(i), 'context': 'full4k', 'evidence_tokens': i} for i in range(16)]
        order = training_order(rows, 42, False, None)
        self.assertEqual(order, training_order(rows, 42, False, None))
        self.assertNotEqual([item['question_id'] for item in order], [item['question_id'] for item in rows])
        saved = {
            'prompt_sha256': PROMPT_SHA256, 'seed': 42, 'lora_r': 16, 'lora_alpha': 32,
            'lr': 1e-4, 'grad_accum': 8, 'max_length': 5120, 'longest': False, 'limit': None,
            'rows': 16, 'order_sha256': order_sha256(order), 'completed': 8,
        }
        args = type('Args', (), saved)()
        self.assertEqual(resume_completed(saved, order, args), 8)
        saved['completed'] = 7
        with self.assertRaisesRegex(ValueError, 'accumulation'):
            resume_completed(saved, order, args)
        saved['completed'] = 8
        saved['order_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'row order'):
            resume_completed(saved, order, args)


if __name__ == '__main__':
    unittest.main()
