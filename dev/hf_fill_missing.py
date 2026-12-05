# -*- coding: utf-8 -*-
"""按 rgb.txt/depth.txt 完整清单补齐 HF 序列缺失文件。"""
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MIRROR_BASE = 'https://hf-mirror.com/datasets/voviktyl/TUM_RGBD-SLAM/resolve/main'
UA = {'User-Agent': 'curl/8.4.0'}


def read_list(path):
    entries = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        fields = line.split('#', 1)[0].split()
        if fields:
            entries.append(fields[1])
    return entries


def fetch_file(url, dest):
    for attempt in range(6):
        try:
            request = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read()
            if len(data) == 0:
                raise ValueError('空响应')
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            return len(data)
        except Exception:
            if attempt == 5:
                raise


def main():
    root = Path(sys.argv[1]).resolve()
    relative_root = root.name
    todo = []
    for sub in ('rgb', 'depth'):
        entries = read_list(root / f'{sub}.txt')
        for entry in entries:
            dest = root / entry
            if not (dest.is_file() and dest.stat().st_size > 0):
                todo.append((entry, dest))
    print(f'{relative_root}: 缺失 {len(todo)} 个文件')
    failures = []
    done = 0
    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = [pool.submit(fetch_file, f'{MIRROR_BASE}/{relative_root}/{entry}', dest)
                   for entry, dest in todo]
        for future in futures:
            size = future.result()
            done += 1
            if done % 50 == 0:
                print(f'进度 {done}/{len(todo)}', flush=True)
    if failures:
        print('失败：', failures[:10])
        sys.exit(1)
    print('补齐完成')


if __name__ == '__main__':
    main()
