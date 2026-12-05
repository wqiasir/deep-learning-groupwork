# -*- coding: utf-8 -*-
"""监视全部数据下载：所有目标达到确切字节数（或超时）时退出。

以 background job 运行——job 结束时会话会收到完成通知，这是“知道数据齐了”的
可靠信号，不依赖轮询猜测。
"""
import time
from pathlib import Path

ARCHIVES = Path(__file__).resolve().parent.parent / 'archives'
TARGETS = {
    '官方 desk.tgz': (ARCHIVES / 'rgbd_dataset_freiburg1_desk.tgz', 344011403),
    '官方 rpy.tgz': (ARCHIVES / 'rgbd_dataset_freiburg1_rpy.segments', 410268381),
    '官方 xyz.tgz': (ARCHIVES / 'rgbd_dataset_freiburg1_xyz.segments', 448204271),
    'MCAP rpy': (ARCHIVES / 'fr1_rpy.fo.mcap', 80251308),
    'MCAP xyz': (ARCHIVES / 'fr1_xyz.fo.mcap', 75633770),
}
TIMEOUT_SECONDS = 3 * 3600


def size_of(path):
    if path.is_file():
        return path.stat().st_size
    if path.is_dir():
        return sum(item.stat().st_size for item in path.rglob('*') if item.is_file())
    return 0


def main():
    started = time.monotonic()
    while True:
        report = []
        done = 0
        for name, (path, target) in TARGETS.items():
            size = size_of(path)
            ok = size >= target
            done += ok
            report.append(f'{"[完成]" if ok else "[  ..  ]"} {name}: {size:,} / {target:,}')
        print(f'--- 检查 {time.strftime("%H:%M:%S")}（完成 {done}/{len(TARGETS)}）---')
        for line in report:
            print(line)
        if done == len(TARGETS):
            print('全部数据下载完成')
            break
        if time.monotonic() - started > TIMEOUT_SECONDS:
            print('监视超时（3 小时），仍有未完成项')
            break
        time.sleep(60)


if __name__ == '__main__':
    main()
