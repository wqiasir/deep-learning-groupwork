"""在独立子进程中运行模型，并在主进程中计算图像指标。"""
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np

from .data_io import load_split
from .metrics import ImageMetrics
from .settings import (
    BATCH_SIZE, COURSE_FILES, CPU_THREADS, LOAD_LIMIT_SECONDS, MATERIAL_FILES, MAX_MODEL_BYTES,
    MAX_PARAMETERS, MODEL_FILES, NON_MODEL_NAMES, PER_PAIR_LIMIT_SECONDS, ROOT, STARTUP_LIMIT_SECONDS, VERSION,
)

# 尚未公布时间上限时，仅用于停止卡死的评测。
UNLIMITED_WATCHDOG_SECONDS = 1800.0
WATCHDOG_SLACK_SECONDS = 10.0


def _stop(process):
    if process.poll() is not None:
        return
    try:
        if os.name == 'posix':
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
    except ProcessLookupError:
        pass
    process.wait()


def _snapshot_filter(submission):
    def ignore(directory, names):
        skipped = {name for name in names if name in NON_MODEL_NAMES}
        if Path(directory).resolve() == submission == ROOT:
            skipped |= {name for name in names if name in COURSE_FILES}
        return skipped
    return ignore


def _image_metrics(predictions, targets, indices, batch_size):
    metric = ImageMetrics()
    for start in range(0, len(indices), batch_size):
        chunk = indices[start:start + batch_size]
        metric.update(predictions[chunk], targets[chunk])
    return metric.result()


def _format_psnr(value):
    return '∞（MSE=0）' if value is None else f'{value:.6f} dB'


def _format_limit(value, unit=''):
    return '尚未公布' if value is None else f'{value:g}{unit}'


def _write_reports(result, output):
    (output / '评测数据.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8',
    )
    limits = result['limits']
    lines = ['单张图像新视角生成评测报告', f"评测规则：{VERSION}", f"运行状态：{result['status']}"]
    if 'psnr_db' in result:
        baseline = result['copy_source']
        lines += [
            f"测试图像对数：{result['count']}",
            'PSNR：' + _format_psnr(result['psnr_db']),
            f"SSIM：{result['ssim']:.6f}", f"MSE：{result['mse']:.8f}", f"MAE：{result['mae']:.8f}",
            '直接复制源图（参考）：PSNR ' + _format_psnr(baseline['psnr_db']) + f"，SSIM {baseline['ssim']:.6f}",
        ]
        if len(result['sources']) > 1:
            lines.append('分来源结果：')
            for name, item in result['sources'].items():
                lines.append(f"  {name}：{item['count']} 对，PSNR " + _format_psnr(item['psnr_db'])
                             + '，直接复制源图 ' + _format_psnr(item['copy_source_psnr_db']))
        lines += [
            f"模型相关文件：{result['model_bytes']} 字节（上限：{_format_limit(limits['max_model_bytes'], ' 字节')}）",
            f"模型导入及加载：{result['load_seconds']:.3f} 秒（上限：{_format_limit(limits['load_seconds'], ' 秒')}）",
            f"预测平均每对：{result['per_pair_seconds']:.4f} 秒（上限：{_format_limit(limits['per_pair_seconds'], ' 秒')}）",
            f"预测总耗时：{result['predict_seconds']:.3f} 秒",
            f"CPU 线程数：{CPU_THREADS}，批次大小：{result['batch_size']}",
            f"Python：{result['python_version']}，PyTorch：{result['torch_version']}",
        ]
    if result.get('error'):
        lines.append(f"原因：{result['error']}")
    missing = [name for name, present in result['materials'].items() if not present]
    lines += ['', '材料文件检查：' + ('所列文件均存在' if not missing else '缺少 ' + '、'.join(missing)),
              '此处仅检查所列文件是否存在；报告、训练记录及录屏另行评阅。']
    (output / '评测报告.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def _run_worker(snapshot, runtime, batch_size, count, watchdog, output):
    worker_result, started = runtime / 'result.json', runtime / 'started.json'
    predictions_path = runtime / 'predictions.npy'
    command = [
        sys.executable, str(Path(__file__).with_name('evaluate_model.py')),
        '--submission', str(snapshot), '--inputs', str(runtime / 'inputs.npz'),
        '--predictions', str(predictions_path), '--result', str(worker_result),
        '--started', str(started), '--batch-size', str(batch_size),
    ]
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='-1',
                       OMP_NUM_THREADS=str(CPU_THREADS), MKL_NUM_THREADS=str(CPU_THREADS))
    with (output / '运行日志.txt').open('w', encoding='utf-8') as log:
        process = subprocess.Popen(command, cwd=snapshot, stdout=log, stderr=subprocess.STDOUT,
                                   env=environment, start_new_session=(os.name == 'posix'))
        startup_deadline = time.monotonic() + STARTUP_LIMIT_SECONDS
        evaluation_start = None
        try:
            while process.poll() is None:
                if evaluation_start is None and started.is_file():
                    evaluation_start = json.loads(started.read_text(encoding='utf-8'))['started_at']
                now = time.monotonic()
                if evaluation_start is not None and now - evaluation_start > watchdog:
                    raise TimeoutError(f'模型评测超过 {watchdog:g} 秒，已停止本次评测')
                if evaluation_start is None and now > startup_deadline:
                    raise RuntimeError('环境初始化或数据读取超时，尚未开始模型评测')
                time.sleep(0.05)
        finally:
            _stop(process)
    if not worker_result.is_file():
        raise RuntimeError('评测进程未生成结果，请查看运行日志')
    measured = json.loads(worker_result.read_text(encoding='utf-8'))
    if process.returncode != 0 or measured.get('error'):
        raise RuntimeError(measured.get('error', '评测进程异常退出'))
    if measured.get('count') != count:
        raise ValueError('评测图像对数量与测试数据不一致')
    for field in ('load_seconds', 'predict_seconds'):
        if not math.isfinite(measured[field]) or measured[field] < 0:
            raise ValueError('评测计时无效')
    predictions = np.load(predictions_path, allow_pickle=False)
    return measured, predictions


def evaluate_submission(submission, data_dir, output, *, batch_size=BATCH_SIZE,
                        max_parameters=MAX_PARAMETERS, max_model_bytes=MAX_MODEL_BYTES,
                        load_limit=LOAD_LIMIT_SECONDS, per_pair_limit=PER_PAIR_LIMIT_SECONDS):
    submission, data_dir, output = (Path(value).resolve() for value in (submission, data_dir, output))
    if batch_size <= 0:
        raise ValueError('批次大小必须为正整数')
    for value in (max_parameters, max_model_bytes, load_limit, per_pair_limit):
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError('上限必须为正数')
    output.mkdir(parents=True, exist_ok=True)
    result = {
        'version': VERSION, 'submission': submission.name, 'status': '未完成',
        'batch_size': batch_size, 'cpu_threads': CPU_THREADS,
        'limits': {'max_parameters': max_parameters, 'max_model_bytes': max_model_bytes,
                   'load_seconds': load_limit, 'per_pair_seconds': per_pair_limit},
        'materials': {name: submission.is_dir() and any(submission.glob(name)) for name in MATERIAL_FILES},
    }
    try:
        if not submission.is_dir():
            raise FileNotFoundError('提交文件夹不存在')
        missing = [name for name in MODEL_FILES if not result['materials'][name]]
        if missing:
            raise FileNotFoundError('缺少模型评测文件：' + '、'.join(missing))
        arrays, manifest = load_split(data_dir)
        count = len(arrays['source_images'])
        if load_limit is None or per_pair_limit is None:
            watchdog = UNLIMITED_WATCHDOG_SECONDS
        else:
            watchdog = load_limit + per_pair_limit * count + WATCHDOG_SLACK_SECONDS
        with tempfile.TemporaryDirectory(prefix='view-evaluate-') as temporary:
            runtime = Path(temporary)
            snapshot = runtime / 'submission'
            shutil.copytree(submission, snapshot, ignore=_snapshot_filter(submission))
            model_bytes = sum(path.stat().st_size for path in snapshot.rglob('*') if path.is_file())
            # 子进程只得到源图和相机参数，真实目标图像留在主进程中。
            np.savez(runtime / 'inputs.npz', **{name: arrays[name] for name in (
                'source_images', 'source_intrinsics', 'target_intrinsics', 'target_from_source')})
            try:
                measured, predictions = _run_worker(snapshot, runtime, batch_size, count, watchdog, output)
            except TimeoutError:
                result['status'] = '超时'
                raise
        if predictions.shape != arrays['target_images'].shape or predictions.dtype != np.float32:
            raise ValueError('预测结果的形状或类型无效')
        if not np.isfinite(predictions).all() or np.any((predictions < 0) | (predictions > 1)):
            raise ValueError('预测 RGB 必须为0—1之间的有限浮点数')
        targets = arrays['target_images'].astype(np.float32) / 255.0
        sources = arrays['source_images'].astype(np.float32) / 255.0
        indices = np.arange(count)
        scores = _image_metrics(predictions, targets, indices, batch_size)
        copy_source = _image_metrics(sources, targets, indices, batch_size)
        groups = {}
        for index, sample in enumerate(arrays['sample_ids'].tolist()):
            groups.setdefault(str(sample).split('/', 1)[0], []).append(index)
        per_source = {}
        for name, members in groups.items():
            members = np.asarray(members)
            per_source[name] = {
                'count': len(members),
                'psnr_db': _image_metrics(predictions, targets, members, batch_size)['psnr_db'],
                'copy_source_psnr_db': _image_metrics(sources, targets, members, batch_size)['psnr_db'],
            }
        result.update(measured)
        result.update(scores)
        result.update({
            'model_bytes': model_bytes, 'per_pair_seconds': measured['predict_seconds'] / count,
            'copy_source': copy_source, 'sources': per_source,
            'data_version': manifest['version'], 'test_sha256': manifest['splits']['test']['sha256'],
        })
        exceeded = []
        if max_parameters is not None and result['parameters'] > max_parameters:
            exceeded.append('参数量')
        if max_model_bytes is not None and model_bytes > max_model_bytes:
            exceeded.append('模型相关文件大小')
        if load_limit is not None and result['load_seconds'] > load_limit:
            exceeded.append('加载时间')
        if per_pair_limit is not None and result['per_pair_seconds'] > per_pair_limit:
            exceeded.append('平均每对预测时间')
        if exceeded:
            result['status'] = '超出上限'
            result['error'] = '超出上限：' + '、'.join(exceeded)
        else:
            result['status'] = '完成'
    except Exception as error:
        result['error'] = f'{type(error).__name__}: {error}'
    _write_reports(result, output)
    return result
