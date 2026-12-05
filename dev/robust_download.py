# -*- coding: utf-8 -*-
"""鲁棒的 TUM 官方 tgz 下载器：Range 断点续传 + 读超时断线重连。

用法：python dev/robust_download.py
"""
import ssl
import sys
import time
import urllib.request
from pathlib import Path

BASE = 'https://cvg.cit.tum.de/rgbd/dataset/freiburg1'
FILES = ['rgbd_dataset_freiburg1_desk', 'rgbd_dataset_freiburg1_rpy',
         'rgbd_dataset_freiburg1_xyz']
ARCHIVES = Path(__file__).resolve().parent.parent / 'archives'
UA = {'User-Agent': 'curl/8.4.0'}
CHUNK = 262144


def head_size(url):
    request = urllib.request.Request(url, headers=UA, method='HEAD')
    with urllib.request.urlopen(request, timeout=60) as response:
        return int(response.headers.get('Content-Length', 0))


def download(name):
    url = f'{BASE}/{name}.tgz'
    dest = ARCHIVES / f'{name}.tgz.part'
    try:
        total = head_size(url)
    except Exception as error:
        print(f'{name}: 无法获取大小（{type(error).__name__}）', flush=True)
        return False
    if total <= 0:
        print(f'{name}: 大小未知，跳过', flush=True)
        return False
    print(f'{name}: 目标 {total / 1e6:.1f} MB', flush=True)
    stalls = 0
    started = time.monotonic()
    while True:
        have = dest.stat().st_size if dest.is_file() else 0
        if have >= total:
            print(f'{name}: 完成 {have / 1e6:.1f} MB，耗时 {(time.monotonic() - started) / 60:.1f} 分钟', flush=True)
            return True
        request = urllib.request.Request(url, headers={**UA, 'Range': f'bytes={have}-'})
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                mode = 'ab' if have else 'wb'
                with dest.open(mode) as out:
                    while True:
                        chunk = response.read(CHUNK)
                        if not chunk:
                            break
                        out.write(chunk)
        except Exception as error:
            stalls += 1
            print(f'{name}: 中断（{type(error).__name__}），已下载 '
                  f'{(dest.stat().st_size if dest.is_file() else 0) / 1e6:.1f} MB，'
                  f'第 {stalls} 次重连', flush=True)
            time.sleep(5)
            if stalls > 200:
                return False


def main():
    ARCHIVES.mkdir(exist_ok=True)
    for name in FILES:
        ok = download(name)
        print(f'{name}: {"成功" if ok else "失败"}', flush=True)
    print('全部结束')


if __name__ == '__main__':
    main()
