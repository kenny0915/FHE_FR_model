"""Load the author's RecordIO reader without resolving this repo's dataset.py."""
from importlib import import_module, util
from importlib.machinery import PathFinder
from pathlib import Path
import sys


def load_author_dataset_builder(repo):
    """Select author packages explicitly, including dataset/ without __init__.py.

    Prepending sys.path alone is insufficient: a later dataset.py wins over an
    earlier namespace package. Keep the author packages registered for reader
    imports during training, and reject already imported conflicting packages.
    """
    repo = Path(repo).resolve()
    if not (repo / 'distill' / 'data.py').is_file() or not (repo / 'dataset').is_dir():
        raise ValueError(f'author repo must contain distill/data.py and dataset/: {repo}')

    names = ['dataset', 'distill']
    if (repo / 'tools').is_dir():
        names.insert(0, 'tools')
    specs = {}
    # Validate everything before changing import state.
    for name in names:
        spec = PathFinder.find_spec(name, [str(repo)])
        if spec is None or spec.submodule_search_locations is None:
            raise ImportError(f'cannot load author package {name} from {repo}')
        existing = sys.modules.get(name)
        if existing is not None:
            paths = [Path(p).resolve() for p in getattr(existing, '__path__', ())]
            if paths != [repo / name]:
                raise ImportError(
                    f'{name} is already imported from outside {repo}; '
                    'run the Youwei trainer in a fresh Python process')
        specs[name] = spec

    sys.path.insert(0, str(repo))
    for name, spec in specs.items():
        if name not in sys.modules:
            package = util.module_from_spec(spec)
            sys.modules[name] = package
            if spec.loader is not None:
                spec.loader.exec_module(package)
    builder = import_module('distill.data').build_train_dataset
    record_module = sys.modules.get('dataset.record_dataset')
    if record_module is not None and hasattr(record_module, 'scan_labels'):
        from youwei_works.record_index import scan_labels
        record_module.scan_labels = scan_labels
    return builder
