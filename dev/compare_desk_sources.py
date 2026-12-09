# -*- coding: utf-8 -*-
"""比对 HuggingFace 镜像的 desk 序列与官方 tgz 解压内容是否逐字节一致。"""
import hashlib
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / 'archives' / 'rgbd_dataset_freiburg1_desk.tgz'
HF_DIR = ROOT / 'dev' / 'hf_desk'
OFFICIAL_DIR = ROOT / 'dev' / 'official_desk_check'


def md5_of(path):
    digest = hashlib.md5()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    if not OFFICIAL_DIR.exists():
        print('解压官方 desk.tgz …')
        with tarfile.open(ARCHIVE, 'r:gz') as archive:
            archive.extractall(OFFICIAL_DIR)
    roots = [p for p in OFFICIAL_DIR.rglob('groundtruth.txt')]
    official_root = roots[0].parent
    print('官方解压根目录:', official_root)
    diffs, missing, same = [], [], 0
    names = set()
    for sub in ('rgb', 'depth'):
        for path in (HF_DIR / sub).iterdir():
            names.add(f'{sub}/{path.name}')
        for path in (official_root / sub).iterdir():
            names.add(f'{sub}/{path.name}')
    for name in sorted(names):
        hf_path = HF_DIR / name
        official_path = official_root / name
        if not hf_path.is_file():
            missing.append(('HF缺失', name))
            continue
        if not official_path.is_file():
            missing.append(('官方缺失', name))
            continue
        if md5_of(hf_path) != md5_of(official_path):
            diffs.append(name)
        else:
            same += 1
    for name in ('rgb.txt', 'depth.txt', 'groundtruth.txt'):
        if md5_of(HF_DIR / name) != md5_of(official_root / name):
            diffs.append(name)
        else:
            same += 1
    print(f'逐文件比对：一致 {same} 个，内容不同 {len(diffs)} 个，缺失 {len(missing)} 个')
    if diffs[:10]:
        print('不同的文件示例：', diffs[:10])
    if missing[:10]:
        print('缺失示例：', missing[:10])


if __name__ == '__main__':
    main()
