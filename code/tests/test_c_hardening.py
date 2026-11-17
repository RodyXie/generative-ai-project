import argparse
from contextlib import redirect_stdout
import copy
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from c_generate import execute, load_model, resolve_settings
from c_make_pilot import make_pilot
from c_preflight import load_dataset, load_selections, select_questions
from c_runtime import assert_contract, commit_record, recover_journal, run_lock


def fixture(root):
    processed = root / 'data/processed'
    raw_dir = root / 'data/raw'
    processed.mkdir(parents=True)
    raw_dir.mkdir(parents=True)
    candidates = [
        {'id': 'p::p0', 'type': 'paragraph', 'order': 0, 'section': 'Intro', 'text': 'red fox', 'eval_string': 'red fox'},
        {'id': 'p::p1', 'type': 'paragraph', 'order': 1, 'section': 'Results', 'text': 'blue fox', 'eval_string': 'blue fox'},
        {'id': 'p::c0', 'type': 'caption', 'order': 2, 'section': '', 'text': 'caption', 'eval_string': 'FLOAT SELECTED: caption'},
    ]
    paper = {'paper_id': 'p', 'title': 'Title', 'abstract': 'Summary', 'candidates': candidates}
    questions, raw_qas, selections = [], [], []
    for i, kind in enumerate(['extractive', 'abstractive', 'boolean', 'none'] * 2):
        answer = {'extractive': 'red fox', 'abstractive': 'blue fox', 'boolean': 'Yes' if i == 2 else 'No', 'none': 'Unanswerable'}[kind]
        evidence = [] if kind == 'none' else ['red fox']
        questions.append({'question_id': f'q{i}', 'paper_id': 'p', 'question': f'Why {i}?',
            'has_float_evidence': kind != 'none' and i % 2 == 0,
            'references': [{'answer': answer, 'type': kind, 'evidence': evidence,
                            'evidence_ids': [] if kind == 'none' else ['p::p0'], 'eligible': kind != 'none'}]})
        annotation = {'answer': {'unanswerable': kind == 'none',
            'extractive_spans': ['red fox'] if kind == 'extractive' else [],
            'free_form_answer': 'blue fox' if kind == 'abstractive' else '',
            'yes_no': answer == 'Yes' if kind == 'boolean' else None, 'evidence': evidence}}
        raw_qas.append({'question_id': f'q{i}', 'question': f'Why {i}?', 'answers': [annotation]})
        selections.append({'question_id': f'q{i}', 'paper_id': 'p', 'method': 'human',
                           'ranked_ids': ['p::c0', 'p::p1', 'p::p0']})
    (processed / 'candidates_dev.jsonl').write_text(json.dumps(paper) + '\n')
    (processed / 'questions_dev.jsonl').write_text(''.join(json.dumps(q) + '\n' for q in questions))
    (raw_dir / 'qasper-dev-v0.3.json').write_text(json.dumps({'p': {'qas': raw_qas}}))
    selection_path = root / 'human.jsonl'
    selection_path.write_text(''.join(json.dumps(s) + '\n' for s in selections))
    return processed, questions, selection_path


class HandoffTests(unittest.TestCase):
    def test_review_csv_neutralizes_formulas_without_altering_json_answers(self):
        from c_review_outputs import spreadsheet_text
        for value in ['=1+1', '+SUM(A1)', '-1+2', '@SUM(A1)', '  =1+1', '\t=1+1', '\r=1+1', '\n=1+1']:
            self.assertEqual(spreadsheet_text(value), "'" + value)
        for value in ['Yes', 'No improvement', 'A=B', 0, False]:
            self.assertEqual(spreadsheet_text(value), value)

    def test_pilot_is_deterministic_and_covers_types_yes_no(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, questions, _ = fixture(Path(tmp))
            a = make_pilot(questions, size=8)
            b = make_pilot(list(reversed(questions)), size=8)
            self.assertEqual([q['question_id'] for q in a], [q['question_id'] for q in b])
            self.assertEqual(len({q['references'][0]['type'] for q in a}), 4)
            self.assertEqual({q['references'][0]['answer'] for q in a if q['references'][0]['type'] == 'boolean'}, {'Yes', 'No'})

    def test_preflight_rejects_missing_and_wrong_method(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir, questions, selection_path = fixture(Path(tmp))
            papers, loaded = load_dataset(data_dir)
            self.assertEqual(len(load_selections(selection_path, papers, loaded, 'human')), 8)
            with self.assertRaisesRegex(ValueError, 'method mismatch'):
                load_selections(selection_path, papers, loaded, 'bm25')
            rows = selection_path.read_text().splitlines()
            selection_path.write_text('\n'.join(rows[:-1]) + '\n')
            with self.assertRaisesRegex(ValueError, 'coverage mismatch'):
                load_selections(selection_path, papers, loaded, 'human')

    def test_pilot_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, questions, _ = fixture(Path(tmp))
            path = Path(tmp) / 'pilot.json'
            path.write_text(json.dumps(['q0', 'q0']))
            with self.assertRaises(ValueError):
                select_questions(questions, path)

    def test_moving_model_revision_is_rejected(self):
        args = argparse.Namespace(config=None, model='Qwen/Qwen2.5-7B-Instruct', revision='main',
                                  dtype='float32', max_new_tokens=4, seed=42)
        with self.assertRaisesRegex(ValueError, 'immutable'):
            resolve_settings(args)


class DurableRunTests(unittest.TestCase):
    def prepared(self):
        return [{'question_id': 'q0', 'predicted_evidence': []}]

    def row(self):
        return {'question_id': 'q0', 'prediction': {'question_id': 'q0', 'predicted_answer': 'Yes', 'predicted_evidence': []},
                'trace': {'question_id': 'q0'}}

    def test_torn_tail_is_repaired_without_losing_committed_answer(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'records.jsonl'
            with path.open('w') as stream:
                commit_record(stream, self.row())
            with path.open('ab') as stream:
                stream.write(b'{"question')
            records, repaired = recover_journal(path, self.prepared())
            self.assertEqual(repaired, len(b'{"question'))
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]['prediction']['predicted_answer'], 'Yes')
            self.assertTrue(path.read_bytes().endswith(b'\n'))

    def test_committed_corruption_is_rejected_not_repaired(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'records.jsonl'
            with path.open('w') as stream:
                commit_record(stream, self.row())
            path.write_text(path.read_text().replace('Yes', 'No'))
            before = path.read_bytes()
            with self.assertRaisesRegex(ValueError, 'checksum'):
                recover_journal(path, self.prepared())
            self.assertEqual(path.read_bytes(), before)

    def test_contract_and_exclusive_writer(self):
        with tempfile.TemporaryDirectory() as tmp:
            with run_lock(tmp):
                with self.assertRaisesRegex(ValueError, 'Another process'):
                    with run_lock(tmp):
                        pass
        with self.assertRaisesRegex(ValueError, 'Resume refused'):
            assert_contract({'schema_version': 2, 'resume_contract': {'model': 'old'}}, {'model': 'new'})


# Integration tests create random tiny Qwen weights locally. They test execution,
# interruption, and result integrity, never pretrained-Qwen performance.
try:
    import transformers
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


@unittest.skipUnless(HAS_TRANSFORMERS, 'Install requirements_c.txt for CPU integration tests.')
class TinyModelIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tokenizers import Tokenizer
        from tokenizers.models import BPE
        from tokenizers.pre_tokenizers import ByteLevel
        from tokenizers.decoders import ByteLevel as ByteLevelDecoder
        from tokenizers.trainers import BpeTrainer
        from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.data_dir, _, cls.selections = fixture(cls.root)
        cls.model_dir = cls.root / 'tiny-random-qwen-execution-only'
        backend = Tokenizer(BPE(unk_token='[UNK]'))
        backend.pre_tokenizer = ByteLevel(add_prefix_space=False)
        backend.decoder = ByteLevelDecoder()
        backend.train_from_iterator(['red fox blue fox Why Answer Yes No'],
            BpeTrainer(vocab_size=300, initial_alphabet=ByteLevel.alphabet(),
                       special_tokens=['[UNK]', '[PAD]', '[EOS]']))
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='[UNK]', pad_token='[PAD]', eos_token='[EOS]',
                                            model_input_names=['input_ids', 'attention_mask'])
        tokenizer.chat_template = "{% for message in messages %}{{ message['role'] + ': ' + message['content'] + '\\n' }}{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
        tokenizer.save_pretrained(cls.model_dir)
        backend.model.save(str(cls.model_dir))
        config = Qwen2Config(vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
            max_position_embeddings=32768, eos_token_id=2, pad_token_id=1,
            tokenizer_class='PreTrainedTokenizerFast')
        Qwen2ForCausalLM(config).save_pretrained(cls.model_dir)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def args(self, name):
        return argparse.Namespace(condition='question-only', config=None, data_dir=self.data_dir,
            selections=None, question_ids=None, out_dir=self.root / name, model=str(self.model_dir),
            revision=None, device='cpu', dtype='float32', max_new_tokens=4, limit=3,
            longest_first=False, seed=42, prepare_only=False, local_files_only=True, resume=False)

    def test_real_tiny_model_interrupt_resume_and_completed_noop(self):
        import torch
        args = self.args('interrupt-run')
        original_loader = load_model
        calls = []

        def interrupting_loader(*arguments):
            model = original_loader(*arguments)
            generate = model.generate
            def interrupted_generate(*a, **kw):
                calls.append(1)
                if len(calls) == 2:
                    raise KeyboardInterrupt('Simulated job wall-time interruption')
                return generate(*a, **kw)
            model.generate = interrupted_generate
            return model

        with patch('c_generate.load_model', side_effect=interrupting_loader), redirect_stdout(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                execute(args)
        journal = args.out_dir / 'records_dev.jsonl'
        first_committed = journal.read_text().splitlines()[0]
        manifest = json.loads((args.out_dir / 'run.json').read_text())
        self.assertEqual(manifest['status'], 'interrupted')
        self.assertEqual(manifest['completed_questions'], 1)
        self.assertEqual([p['phase'] for p in manifest['attempts'][0]['phases']], ['model_loading', 'generation'])
        with journal.open('ab') as stream:
            stream.write(b'{"incomplete')
        args.resume = True
        with redirect_stdout(io.StringIO()):
            execute(args)
        self.assertEqual(journal.read_text().splitlines()[0], first_committed)
        records = [json.loads(line) for line in journal.read_text().splitlines()]
        self.assertEqual([r['question_id'] for r in records], ['q0', 'q1', 'q2'])
        manifest = json.loads((args.out_dir / 'run.json').read_text())
        self.assertEqual(manifest['status'], 'complete')
        self.assertEqual(manifest['attempts'][1]['resumed_from_questions'], 1)
        self.assertEqual(manifest['attempts'][1]['repaired_uncommitted_bytes'], len(b'{"incomplete'))
        self.assertGreater(manifest['attempts'][1]['phases'][0]['cpu_peak_rss_sampled_bytes'], 0)
        # A hard kill can occur after the last commit but before telemetry/status are saved.
        manifest['status'] = 'generating'
        manifest.pop('generation_wall_seconds')
        manifest['attempts'][-1].pop('ended_at_utc')
        (args.out_dir / 'run.json').write_text(json.dumps(manifest))
        with patch('c_generate.load_model', side_effect=AssertionError('Completed run must not reload weights')), redirect_stdout(io.StringIO()):
            execute(args)
        manifest = json.loads((args.out_dir / 'run.json').read_text())
        self.assertTrue(manifest['telemetry_incomplete'])
        self.assertIn('generation_wall_seconds', manifest)
        changed = copy.copy(args)
        changed.max_new_tokens = 5
        with self.assertRaisesRegex(ValueError, 'Resume refused'):
            execute(changed)

    def test_prepare_to_generate_and_refuse_changed_inputs(self):
        args = self.args('prepared-run')
        args.prepare_only = True
        with patch('c_generate.load_model', side_effect=AssertionError('prepare-only loaded weights')), redirect_stdout(io.StringIO()):
            execute(args)
        args.resume = True
        args.prepare_only = False
        with redirect_stdout(io.StringIO()):
            execute(args)
        path = args.out_dir / 'inputs_dev.jsonl'
        path.write_text(path.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'modified'):
            execute(args)

    def test_model_loading_failure_records_phase_and_preserves_restart(self):
        args = self.args('failed-load-run')
        with patch('c_generate.load_model', side_effect=RuntimeError('simulated host-memory failure')), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, 'host-memory'):
                execute(args)
        manifest = json.loads((args.out_dir / 'run.json').read_text())
        self.assertEqual(manifest['status'], 'failed')
        self.assertEqual(manifest['completed_questions'], 0)
        self.assertEqual(manifest['attempts'][0]['phases'][0]['status'], 'failed')
        args.resume = True
        with redirect_stdout(io.StringIO()):
            execute(args)
        self.assertEqual(json.loads((args.out_dir / 'run.json').read_text())['status'], 'complete')

    def test_low_memory_loader_uses_single_device_without_postload_move(self):
        import torch
        args = self.args('unused')
        model_class = unittest.mock.Mock()
        loaded = load_model(torch, model_class, args, 'cpu')
        kwargs = model_class.from_pretrained.call_args.kwargs
        self.assertEqual(kwargs['device_map'], {'': 'cpu'})
        self.assertTrue(kwargs['low_cpu_mem_usage'])
        self.assertTrue(kwargs['use_safetensors'])
        self.assertFalse(kwargs['trust_remote_code'])
        model_class.from_pretrained.return_value.to.assert_not_called()

    def test_subset_summary_and_human_review_export(self):
        from c_summarize import main as summarize
        from c_review_outputs import main as review
        first = self.args('summary-question-only')
        second = self.args('summary-human')
        second.condition, second.selections = 'human', self.selections
        with redirect_stdout(io.StringIO()):
            execute(first)
            execute(second)
        command = ['c_summarize.py', '--runs', str(first.out_dir), str(second.out_dir),
                   '--gold', str(self.data_dir.parent / 'raw/qasper-dev-v0.3.json'),
                   '--output', str(self.root / 'pilot.csv')]
        with patch.object(sys, 'argv', command), self.assertRaisesRegex(ValueError, 'Subset runs'):
            summarize()
        with patch.object(sys, 'argv', command + ['--allow-subset']), redirect_stdout(io.StringIO()):
            summarize()
        with (self.root / 'pilot.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row['scope'] for row in rows], ['pilot_subset', 'pilot_subset'])
        self.assertEqual([int(row['questions']) for row in rows], [3, 3])
        with patch.object(sys, 'argv', ['c_review_outputs.py', '--run-dir', str(first.out_dir)]), redirect_stdout(io.StringIO()):
            review()
        flags = json.loads((first.out_dir / 'review_flags_dev.json').read_text())
        self.assertEqual(flags['questions'], 3)
        self.assertFalse(flags['human_review_completed'])
        third = self.args('summary-human-different-subset')
        third.condition, third.selections, third.limit = 'human', self.selections, 2
        with redirect_stdout(io.StringIO()):
            execute(third)
        command[3] = str(third.out_dir)
        with patch.object(sys, 'argv', command + ['--allow-subset']), self.assertRaisesRegex(ValueError, 'different question IDs'):
            summarize()


if __name__ == '__main__':
    unittest.main()
