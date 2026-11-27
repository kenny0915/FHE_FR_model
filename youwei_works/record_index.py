"""Author-reader compatible label scan, including image-only RecordIO files."""
import numpy as np


def scan_labels(reader, progress=True):
    # MS1M exports may contain only image records starting at key 1, without
    # InsightFace's optional directory record at key 0.
    try:
        header = reader.read_ir_header(0)
    except KeyError:
        header = None
    if header is not None and header.flag > 0:
        imgidx = np.arange(1, int(np.asarray(header.label).reshape(-1)[0]), dtype=np.int64)
    else:
        keys = reader._keys if hasattr(reader, '_keys') else sorted(reader.keys)
        imgidx = np.asarray(keys, dtype=np.int64)
    labels = np.empty(len(imgidx), dtype=np.int64)
    interval = max(1, len(imgidx)//20)
    for i, key in enumerate(imgidx):
        label = reader.read_ir_header(int(key)).label
        labels[i] = int(np.asarray(label).reshape(-1)[0])
        if progress and (i % interval == 0 or i == len(imgidx)-1):
            print(f'scanned {i+1}/{len(imgidx)} record headers', flush=True)
    return imgidx, labels
