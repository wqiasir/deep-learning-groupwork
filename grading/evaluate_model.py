"""评测子进程：只读取源 RGB 与相机参数，加载模型并保存预测结果。"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback

from settings import CPU_THREADS


def evaluate(args):
    import numpy as np
    import torch
    from metrics import validate_rgb_output
    from parameters import count_parameters

    if hasattr(os, 'sched_setaffinity'):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    torch.set_num_threads(CPU_THREADS)
    torch.set_num_interop_threads(CPU_THREADS)
    torch.set_default_device('cpu')
    torch.manual_seed(0)
    np.random.seed(0)
    with np.load(args.inputs, allow_pickle=False) as source:
        images = torch.from_numpy(source['source_images'].astype(np.float32) / 255.0)
        source_k = torch.from_numpy(source['source_intrinsics'].astype(np.float32))
        target_k = torch.from_numpy(source['target_intrinsics'].astype(np.float32))
        transforms = torch.from_numpy(source['target_from_source'].astype(np.float32))
    predictions = np.empty(tuple(images.shape), dtype=np.float32)

    # 数据和框架准备结束后开始计时，包含学生模块导入、初始化、加载与预测。
    started_at = time.monotonic()
    pending = args.started.with_suffix('.tmp')
    pending.write_text(json.dumps({'started_at': started_at}), encoding='utf-8')
    pending.replace(args.started)
    sys.path.insert(0, str(args.submission))
    spec = importlib.util.spec_from_file_location('model', args.submission / 'model.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules['model'] = module
    spec.loader.exec_module(module)
    model = module.ViewSynthesizer()
    model.load_model(str(args.submission / 'model.pt'))
    parameters = count_parameters(getattr(model, 'network', None))
    load_seconds = time.monotonic() - started_at

    predict_seconds = 0.0
    for start in range(0, len(images), args.batch_size):
        end = min(start + args.batch_size, len(images))
        batch_started = time.monotonic()
        with torch.no_grad():
            output = model.predict(images[start:end], source_k[start:end], target_k[start:end], transforms[start:end])
        predict_seconds += time.monotonic() - batch_started
        if torch.get_num_threads() != CPU_THREADS:
            raise RuntimeError(f'不得修改 PyTorch 线程数，评测使用 {CPU_THREADS} 个线程')
        predictions[start:end] = validate_rgb_output(output, (end - start, *images.shape[1:]))
    np.save(args.predictions, predictions, allow_pickle=False)
    return {
        'count': len(images), 'parameters': parameters,
        'load_seconds': load_seconds, 'predict_seconds': predict_seconds,
        'python_version': platform.python_version(), 'torch_version': torch.__version__,
    }


def main():
    parser = argparse.ArgumentParser()
    for name in ('submission', 'inputs', 'predictions', 'result', 'started'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--batch-size', required=True, type=int)
    args = parser.parse_args()
    try:
        result, status = evaluate(args), 0
    except Exception as error:
        result, status = {'error': f'{type(error).__name__}: {error}'}, 1
        traceback.print_exc()
    args.result.write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')
    return status


if __name__ == '__main__':
    sys.exit(main())
