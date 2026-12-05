# -*- coding: utf-8 -*-
"""多线程分片下载 TUM 官方 tgz（每片 Range 续传，测速与最终下载共用）。

用法：
    python dev/parallel_download.py --probe      # 8 线程测 30 秒速度
    python dev/parallel_download.py              # 完整下载三个文件
"""
import argparse
import sys
import threading
import time
import urllib.request
from pathlib import Path

BASE = 'https://cvg.cit.tum.de/rgbd/dataset/freiburg1'
FILES = ['rgbd_dataset_freiburg1_desk', 'rgbd_dataset_freiburg1_rpy',
         'rgbd_dataset_freiburg1_xyz']
ARCHIVES = Path(__file__).resolve().parent.parent / 'archives'
UA = {'User-Agent': 'curl/8.4.0'}
CHUNK = 65536


def head_size(url):
    request = urllib.request.Request(url, headers=UA, method='HEAD')
    with urllib.request.urlopen(request, timeout=60) as response:
        return int(response.headers.get('Content-Length', 0))


class Segment:
    def __init__(self, url, start, end, path):
        self.url, self.start, self.end, self.path = url, start, end, path
        self.written = 0

    def run(self, stop_event):
        have = self.path.stat().st_size if self.path.is_file() else 0
        if have >= self.end - self.start + 1:
            return
        attempts = 0
        while not stop_event.is_set() and attempts < 300:
            offset = self.start + (self.path.stat().st_size if self.path.is_file() else 0)
            if offset > self.end:
                return
            request = urllib.request.Request(
                self.url, headers={**UA, 'Range': f'bytes={offset}-{self.end}'})
            try:
                with urllib.request.urlopen(request, timeout=40) as response:
                    with self.path.open('ab') as out:
                        while not stop_event.is_set():
                            chunk = response.read(CHUNK)
                            if not chunk:
                                break
                            out.write(chunk)
                            self.written += len(chunk)
            except Exception:
                attempts += 1
                time.sleep(3)


def probe():
    url = f'{BASE}/{FILES[1]}.tgz'
    total = head_size(url)
    threads, segments = 8, []
    tmp = ARCHIVES / 'probe_segments'
    tmp.mkdir(exist_ok=True)
    stop = threading.Event()
    seg_size = total // threads
    for i in range(threads):
        path = tmp / f'seg{i}'
        path.unlink(missing_ok=True)
        segments.append(Segment(url, i * seg_size, (i + 1) * seg_size - 1, path))
    before = sum(p.stat().st_size for p in tmp.glob('seg*') if p.is_file())
    workers = [threading.Thread(target=s.run, args=(stop,), daemon=True) for s in segments]
    for w in workers:
        w.start()
    time.sleep(30)
    stop.set()
    for w in workers:
        w.join(timeout=10)
    after = sum(p.stat().st_size for p in tmp.glob('seg*') if p.is_file())
    speed = (after - before) / 30 / 1024
    print(f'8 线程 30 秒共下载 {(after - before) / 1e6:.1f} MB，平均 {speed:.0f} KB/s')
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)


def download_all(threads=16):
    for name in FILES:
        url = f'{BASE}/{name}.tgz'
        total = head_size(url)
        target = ARCHIVES / f'{name}.tgz'
        if target.is_file() and target.stat().st_size == total:
            print(f'{name}: 已完整', flush=True)
            continue
        print(f'{name}: {total / 1e6:.1f} MB，{threads} 线程分片下载', flush=True)
        tmp = ARCHIVES / f'{name}.segments'
        tmp.mkdir(exist_ok=True)
        stop = threading.Event()
        seg_size = total // threads
        segments = []
        for i in range(threads):
            start = i * seg_size
            end = (i + 1) * seg_size - 1 if i < threads - 1 else total - 1
            segments.append(Segment(url, start, end, tmp / f'seg{i:02d}'))
        workers = [threading.Thread(target=s.run, args=(stop,), daemon=True) for s in segments]
        for w in workers:
            w.start()
        started = time.monotonic()
        last_report = started
        last_size = 0
        while any(w.is_alive() for w in workers):
            time.sleep(15)
            now = time.monotonic()
            size = sum(p.stat().st_size for p in tmp.glob('seg*') if p.is_file())
            rate = (size - last_size) / (now - last_report) / 1024
            print(f'  {name}: {size / 1e6:.1f}/{total / 1e6:.1f} MB（{rate:.0f} KB/s）', flush=True)
            last_size, last_report = size, now
        stop.set()
        for w in workers:
            w.join(timeout=10)
        sizes = [p.stat().st_size for p in sorted(tmp.glob('seg*'))]
        if sum(sizes) != total:
            print(f'{name}: 分片不完整 {sum(sizes)}/{total}，保留分片稍后续传', flush=True)
            continue
        with target.open('wb') as out:
            for path in sorted(tmp.glob('seg*')):
                out.write(path.read_bytes())
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
        print(f'{name}: 完成（{(time.monotonic() - started) / 60:.1f} 分钟）', flush=True)
    print('全部结束')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--threads', type=int, default=16)
    args = parser.parse_args()
    if args.probe:
        probe()
    else:
        download_all(args.threads)
