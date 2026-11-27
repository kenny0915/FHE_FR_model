"""Exercise import collisions in fresh interpreters, as in the real trainer."""
from pathlib import Path
import subprocess
import sys

import pytest

from youwei_works.author_data import load_author_dataset_builder


@pytest.mark.parametrize('regular_dataset_package', [False, True])
def test_author_reader_wins_over_repo_modules(tmp_path, regular_dataset_package):
    author = tmp_path / 'author'
    for name in ('distill', 'dataset', 'tools'):
        (author / name).mkdir(parents=True)
    for name in ('distill', 'tools'):
        (author / name / '__init__.py').write_text('')
    if regular_dataset_package:
        (author / 'dataset' / '__init__.py').write_text('')
    (author / 'tools' / 'record.py').write_text('VALUE = "author"\n')
    (author / 'dataset' / 'record_dataset.py').write_text(
        'from tools.record import VALUE\n'
        'class RecordDataset:\n'
        '    value = VALUE\n')
    (author / 'distill' / 'data.py').write_text(
        'from dataset.record_dataset import RecordDataset\n'
        'def build_train_dataset():\n'
        '    return RecordDataset()\n')
    shadow = tmp_path / 'shadow'
    shadow.mkdir()
    (shadow / 'dataset.py').write_text('raise RuntimeError("wrong dataset")\n')
    (shadow / 'tools').mkdir()
    (shadow / 'tools' / '__init__.py').write_text('raise RuntimeError("wrong tools")\n')
    code = '''
import pickle
import sys
from youwei_works.author_data import load_author_dataset_builder
sys.path.insert(0, sys.argv[2])
builder = load_author_dataset_builder(sys.argv[1])
sample = builder()
assert sample.value == 'author'
assert pickle.loads(pickle.dumps(sample)).value == 'author'
assert load_author_dataset_builder(sys.argv[1]) is builder
'''
    subprocess.run([sys.executable, '-c', code, str(author), str(shadow)],
                   cwd=Path(__file__).resolve().parents[1], check=True,
                   capture_output=True, text=True)


def test_author_reader_rejects_incomplete_checkout(tmp_path):
    with pytest.raises(ValueError, match='distill/data.py'):
        load_author_dataset_builder(tmp_path)


def test_author_reader_rejects_preloaded_conflicting_module(tmp_path, monkeypatch):
    import types
    (tmp_path / 'distill').mkdir()
    (tmp_path / 'distill' / 'data.py').write_text('')
    (tmp_path / 'dataset').mkdir()
    monkeypatch.setitem(sys.modules, 'dataset', types.ModuleType('dataset'))
    with pytest.raises(ImportError, match='fresh Python process'):
        load_author_dataset_builder(tmp_path)
