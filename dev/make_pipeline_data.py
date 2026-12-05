# -*- coding: utf-8 -*-
"""流程验证数据生成：用 desk 序列同时充当三个 split（仅用于打通训练/评测流程，
正式数据由 download_data.py 以官方 tgz 按正确划分生成）。"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

# Python 3.8 兼容补丁：data_tools 使用了 3.9+ 的 Path.is_relative_to 与 3.11+ 的 hashlib.file_digest。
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

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import data_tools


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sequence', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent.parent / 'depth_data')
    parser.add_argument('--max-train', type=int, default=384)
    parser.add_argument('--max-val', type=int, default=96)
    parser.add_argument('--max-test', type=int, default=96)
    args = parser.parse_args()

    args.tolerance = 0.02
    args.height, args.width = 120, 160
    args.min_depth, args.max_depth = 0.1, 10.0
    args.pair_gap, args.min_translation = 8, 0.01
    args.max_translation, args.max_rotation = 0.15, 15.0
    args.version = 'pipeline-validation-desk-only'
    args.output.mkdir(parents=True, exist_ok=True)

    manifest = {
        'format': 'single-image-view-npz-v1', 'version': args.version,
        'source': 'TUM RGB-D benchmark (freiburg1_desk, pipeline validation only)',
        'license': 'CC BY 4.0', 'height': args.height, 'width': args.width,
        'depth_unit': 'metre', 'min_depth': args.min_depth, 'max_depth': args.max_depth,
        'association_tolerance_seconds': args.tolerance, 'splits': {},
        'camera_model': 'pinhole', 'pose_convention': data_tools.__doc__ or 'X_target = target_from_source @ X_source',
        'pair_gap': args.pair_gap, 'min_translation_metres': args.min_translation,
        'max_translation_metres': args.max_translation, 'max_rotation_degrees': args.max_rotation,
    }
    limits = {'train': args.max_train, 'val': args.max_val, 'test': args.max_test}
    for split in ('train', 'val', 'test'):
        batch, sequence = data_tools.read_sequence(args.sequence.resolve(), args, limits[split])
        path = args.output / (split + '.npz')
        np.savez_compressed(path, **batch)
        with path.open('rb') as source:
            checksum = hashlib.file_digest(source, 'sha256').hexdigest()
        manifest['splits'][split] = {'file': path.name, 'sha256': checksum,
                                     'count': len(batch['sample_ids']), 'sequences': [sequence]}
        print(f'{split}: {len(batch["sample_ids"])} 对图像')
    (args.output / 'manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('数据目录：', args.output.resolve())


if __name__ == '__main__':
    main()
