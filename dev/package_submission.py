# -*- coding: utf-8 -*-
"""打包提交材料：复制最新评测报告，清理缓存，生成 24050932吕展颜.zip。"""
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUBMIT = ROOT / '24050932吕展颜'
ZIP_PATH = ROOT / '24050932吕展颜.zip'


def main():
    candidates = sorted((ROOT / 'outputs' / '自测结果').glob('*/评测报告.txt'))
    if candidates:
        shutil.copy2(candidates[-1], SUBMIT / '评测报告.txt')
        print('评测报告.txt 已复制自：', candidates[-1].parent.name)
    else:
        print('警告：未找到评测报告')
    shutil.rmtree(SUBMIT / '__pycache__', ignore_errors=True)
    print('提交文件夹内容：')
    total = 0
    for path in sorted(SUBMIT.rglob('*')):
        if path.is_file():
            total += path.stat().st_size
            print(f'  {path.relative_to(SUBMIT)}  {path.stat().st_size:,} B')
    print(f'合计 {total:,} 字节')
    with zipfile.ZipFile(ZIP_PATH, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(SUBMIT.rglob('*')):
            if path.is_file():
                archive.write(path, Path(SUBMIT.name) / path.relative_to(SUBMIT))
    print(f'zip 已生成：{ZIP_PATH}（{ZIP_PATH.stat().st_size:,} 字节）')


if __name__ == '__main__':
    main()
