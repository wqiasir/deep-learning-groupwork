"""按需下载官方 RGB-D 序列，并整理为固定的课程数据；数据不随代码入库。"""
import argparse
import hashlib
from pathlib import Path
import tempfile
import urllib.request

from data_tools import main as prepare_main
from grading.data_io import load_split
from grading.settings import DATA_DIR

SOURCES = {
    'train': ('desk', 'e983d6830916e66dc4a46a71368046b149b283de87769690e7aa4e0b9483530c'),
    'val': ('rpy', '78103722a25873dbbb4de027eaa8c810a6382100691f02b6cf95c3adc91c4ac1'),
    'test': ('xyz', 'a0236d97b8c30cd93b653656d2b6c293ff7c982a4130ef2a1a8beecdb124ef98'),
}


def main():
    parser = argparse.ArgumentParser(description='准备单张图像新视角生成课程数据')
    parser.add_argument('--data', type=Path, default=DATA_DIR)
    parser.add_argument('--archives-dir', type=Path, help='已有官方 tgz 数据包的目录，指定后不联网')
    parser.add_argument('--force', action='store_true', help='重新准备数据，替换旧版数据格式')
    args = parser.parse_args()
    if (args.data / 'manifest.json').is_file() and not args.force:
        for split in ('train', 'val', 'test'):
            load_split(args.data, split)
        print('课程数据校验通过，无需重复下载。')
        return
    with tempfile.TemporaryDirectory(prefix='view-download-') as temporary:
        prepare_args = ['--output', str(args.data)]
        for split, (name, checksum) in SOURCES.items():
            filename = f'rgbd_dataset_freiburg1_{name}.tgz'
            if args.archives_dir:
                archive = args.archives_dir / filename
                if not archive.is_file():
                    archive = args.archives_dir / (name + '.tgz')
                if not archive.is_file():
                    raise FileNotFoundError(f'本地数据目录缺少 {filename}')
            else:
                url = f'https://cvg.cit.tum.de/rgbd/dataset/freiburg1/{filename}'
                archive = Path(temporary) / filename
                print('正在下载：', filename, flush=True)
                with urllib.request.urlopen(url, timeout=60) as response, archive.open('wb') as destination:
                    while chunk := response.read(1024 * 1024):
                        destination.write(chunk)
            with archive.open('rb') as source:
                if hashlib.file_digest(source, 'sha256').hexdigest() != checksum:
                    raise ValueError(f'{filename} 校验失败，请使用完整的官方原始数据包')
            prepare_args.extend(['--' + split + '-sequence', str(archive)])
        prepare_main(prepare_args)
    print('原始临时压缩包已清理；课程数据保存在：', args.data.resolve())


if __name__ == '__main__':
    main()
