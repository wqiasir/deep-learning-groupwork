"""学生自测入口：在公开测试集上评测已保存的模型，不重新训练。"""
import argparse
from datetime import datetime
from pathlib import Path

from grading.evaluation import evaluate_submission
from grading.settings import BATCH_SIZE, DATA_DIR, ROOT


def main():
    parser = argparse.ArgumentParser(description='单张图像新视角生成自测：图像指标、模型规模与运行耗时')
    parser.add_argument('--submission', type=Path, default=ROOT, help='含 model.py 和 model.pt 的学号姓名文件夹，例如 123456张三')
    parser.add_argument('--data', type=Path, default=DATA_DIR, help='含 manifest.json 的课程图像对数据目录')
    parser.add_argument('--output', type=Path, help='本次评测报告保存位置')
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE)
    args = parser.parse_args()
    output = args.output or ROOT / 'outputs' / '自测结果' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    result = evaluate_submission(args.submission, args.data, output, batch_size=args.batch_size)
    print((output / '评测报告.txt').read_text(encoding='utf-8'))
    print('详细报告：', (output / '评测报告.txt').resolve())
    return 0 if result['status'] == '完成' else 1


if __name__ == '__main__':
    raise SystemExit(main())
