# -*- coding: utf-8 -*-
"""把 TUM 序列目录整理为额外训练数据 npz（字段与 train.npz 一致）。"""
import sys
from pathlib import Path

import numpy as np

# Python 3.8 兼容补丁（data_tools 使用 3.9+/3.11+ API）。
import hashlib as _hashlib

if not hasattr(_hashlib, 'file_digest'):
    class _DigestResult:
        def __init__(self, value):
            self._value = value

        def hexdigest(self):
            return self._value

    def _file_digest(fileobj, algorithm):
        digest = _hashlib.new(algorithm)
        for chunk in iter(lambda: fileobj.read(1024 * 1024), b''):
            digest.update(chunk)
        return _DigestResult(digest.hexdigest())

    _hashlib.file_digest = _file_digest

from pathlib import Path as _Path

if not hasattr(_Path, 'is_relative_to'):
    def _is_relative_to(self, other):
        try:
            self.absolute().relative_to(Path(other).absolute())
            return True
        except ValueError:
            return False
    _Path.is_relative_to = _is_relative_to

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import data_tools


def main():
    sequence = Path(sys.argv[1]).resolve()
    output = Path(sys.argv[2])
    args = type('Args', (), {})()
    args.tolerance, args.height, args.width = 0.02, 120, 160
    args.min_depth, args.max_depth = 0.1, 10.0
    args.pair_gap, args.min_translation = 8, 0.01
    args.max_translation, args.max_rotation = 0.15, 15.0
    batch, name = data_tools.read_sequence(sequence, args, 10 ** 9)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **batch)
    print(f'{name}: {len(batch["sample_ids"])} 对 → {output}')


if __name__ == '__main__':
    main()
