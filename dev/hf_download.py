# -*- coding: utf-8 -*-
"""从 hf-mirror.com 并行下载 TUM RGB-D 序列散装目录（官方解压内容）。
用法：python dev/hf_download.py rgbd_dataset_freiburg1_desk2
"""
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MIRROR_BASE = 'https://hf-mirror.com/datasets/voviktyl/TUM_RGBD-SLAM/resolve/main'
API_BASE = 'https://hf-mirror.com/api/datasets/voviktyl/TUM_RGBD-SLAM/tree/main'
UA = {'User-Agent': 'curl/8.4.0'}
DEST_ROOT = Path(__file__).resolve().parent / 'hf_seq'


def fetch(url, binary=False):
    for attempt in range(5):
        try:
            request = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read()
            return data if binary else data.decode('utf-8')
        except Exception:
            if attempt == 4:
                raise


def download_one(dest, relative):
    if dest.is_file() and dest.stat().st_size > 0:
        return relative, '已存在'
    data = fetch(f'{MIRROR_BASE}/{relative}', binary=True)
    dest.write_bytes(data)
    return relative, f'{len(data)}B'


def main():
    sequence = sys.argv[1] if len(sys.argv) > 1 else 'rgbd_dataset_freiburg1_desk'
    dest_root = DEST_ROOT / sequence
    files = [f'{sequence}/depth.txt', f'{sequence}/rgb.txt', f'{sequence}/groundtruth.txt']
    for sub in ('rgb', 'depth'):
        listing = json.loads(fetch(f'{API_BASE}/{sequence}/{sub}'))
        files.extend(item['path'] for item in listing if item['type'] == 'file')
    print(f'{sequence}: 共 {len(files)} 个文件', flush=True)
    failures = []
    done = 0
    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = []
        for relative in files:
            dest = dest_root / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.is_file() and dest.stat().st_size > 0:
                done += 1
                continue
            futures.append(pool.submit(download_one, dest, relative))
        for future in futures:
            relative, status = future.result()
            done += 1
            if 'B' not in status:
                failures.append((relative, status))
            if done % 200 == 0:
                print(f'进度 {done}/{len(files)}', flush=True)
    print(f'完成 {done - len(failures)}/{len(files)}')
    if failures:
        for relative, status in failures[:20]:
            print(' 失败:', relative, status)
        sys.exit(1)
    print('全部下载成功 →', dest_root)


if __name__ == '__main__':
    main()
