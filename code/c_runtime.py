"""Durable run state and resource measurements, independent of model loading."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import threading
import time


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                      separators=(',', ':')).encode()).hexdigest()


def file_hash(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


@contextmanager
def run_lock(directory):
    """Released by the OS after an interruption; two workers cannot append together."""
    with (Path(directory) / '.run.lock').open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('Another process is using this run directory.') from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def recover_journal(path, prepared):
    """Only an uncommitted final line is repaired. Committed corruption is an error."""
    path = Path(path)
    if not path.exists():
        return [], 0
    data = path.read_bytes()
    end = data.rfind(b'\n') + 1
    repaired_bytes = len(data) - end
    committed = data[:end]
    records = []
    for index, line in enumerate(committed.splitlines()):
        try:
            row = json.loads(line)
        except (ValueError, UnicodeDecodeError) as exc:
            raise ValueError(f'Corrupt committed journal line {index + 1}.') from exc
        if not isinstance(row, dict) or row.get('_checksum') != digest({k: v for k, v in row.items() if k != '_checksum'}):
            raise ValueError(f'Journal checksum mismatch on committed line {index + 1}.')
        if index >= len(prepared) or row.get('question_id') != prepared[index]['question_id']:
            raise ValueError('Journal is duplicated, out of order, or belongs to another question set.')
        expected = prepared[index]
        pred = row.get('prediction', {})
        if pred.get('question_id') != row['question_id'] or not isinstance(pred.get('predicted_answer'), str):
            raise ValueError('Invalid committed prediction.')
        if pred.get('predicted_evidence') != expected['predicted_evidence']:
            raise ValueError('Committed evidence differs from the prepared input.')
        if not isinstance(row.get('trace'), dict) or row['trace'].get('question_id') != row['question_id']:
            raise ValueError('Invalid committed generation trace.')
        records.append(row)
    # Never mutate a corrupt journal until all complete lines pass validation.
    if repaired_bytes:
        with path.open('r+b') as stream:
            stream.truncate(end)
            stream.flush()
            os.fsync(stream.fileno())
    return records, repaired_bytes


def commit_record(stream, row):
    row = dict(row, _checksum=digest(row))
    stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    stream.flush()
    os.fsync(stream.fileno())


def export_records(directory, condition, records, split='dev'):
    """Predictions and traces are derived views; the single journal is authoritative."""
    directory = Path(directory)
    for name, key in [(f'predictions_{condition}_{split}.jsonl', 'prediction'),
                       (f'generation_{split}.jsonl', 'trace')]:
        target = directory / name
        tmp = target.with_name(target.name + '.tmp')
        with tmp.open('w') as stream:
            for row in records:
                stream.write(json.dumps(row[key], ensure_ascii=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, target)


class PhaseMonitor:
    """Sample process RSS and measure PyTorch CUDA peaks for one named phase.

    RSS is a sampled peak (20 ms), not a guarantee of the OS high-water mark.
    CUDA memory covers PyTorch allocations, not all driver/process memory.
    """
    def __init__(self, torch, device, phase):
        self.torch, self.device, self.phase = torch, device, phase
        self.done = threading.Event()
        self.report = {'phase': phase, 'cpu_peak_rss_sampled_bytes': 0,
                       'rss_sampling_seconds': 0.02, 'wall_seconds': 0.0, 'status': 'not_started'}

    def _sample(self):
        while True:
            self.report['cpu_peak_rss_sampled_bytes'] = max(
                self.report['cpu_peak_rss_sampled_bytes'], self.process.memory_info().rss)
            if self.done.wait(0.02):
                break

    def __enter__(self):
        import psutil
        self.process = psutil.Process()
        if self.device == 'cuda':
            self.torch.cuda.synchronize()
            self.torch.cuda.reset_peak_memory_stats()
        self.started = time.perf_counter()
        self.report['status'] = 'running'
        self.worker = threading.Thread(target=self._sample, daemon=True)
        self.worker.start()
        return self

    def __exit__(self, kind, exc, traceback):
        self.done.set()
        self.worker.join()
        self.report['wall_seconds'] = time.perf_counter() - self.started
        self.report['status'] = 'failed' if exc else 'complete'
        if exc:
            self.report['error'] = f'{type(exc).__name__}: {exc}'
        if self.device == 'cuda':
            self.report['peak_allocated_bytes'] = self.torch.cuda.max_memory_allocated()
            self.report['peak_reserved_bytes'] = self.torch.cuda.max_memory_reserved()
        elif self.device == 'mps':
            self.report['mps_current_allocated_bytes'] = self.torch.mps.current_allocated_memory()


def assert_contract(saved, current):
    if saved.get('schema_version') != 2 or saved.get('resume_contract') != current:
        raise ValueError('Resume refused: model, prompt, tokenizer, runtime, code, data, or question plan changed. Use a new output directory.')
