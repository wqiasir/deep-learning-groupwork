"""调用提交模型生成小幅相机移动的视差 GIF，不提供模型或渲染算法。"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

from grading.data_io import load_split
from grading.metrics import validate_rgb_output
from grading.settings import BATCH_SIZE, CPU_THREADS, DATA_DIR, ROOT


def main():
    parser = argparse.ArgumentParser(description='生成单张照片的新视角动画')
    parser.add_argument('--submission', type=Path, default=ROOT, help='含 model.py 和 model.pt 的学号姓名文件夹，例如 123456张三')
    parser.add_argument('--data', type=Path, default=DATA_DIR)
    parser.add_argument('--image', type=Path, help='可选：使用自选照片，不进行定量评分')
    parser.add_argument('--index', type=int, default=0, help='使用验证集中的源图像编号')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/demo')
    parser.add_argument('--frames', type=int, default=24)
    parser.add_argument('--amplitude', type=float, default=0.05, help='相机平移幅度，单位米')
    parser.add_argument('--focal', type=float, help='自选照片缩放到160×120后假定的焦距，单位像素')
    args = parser.parse_args()
    if args.frames < 4 or not np.isfinite(args.amplitude) or not 0 < args.amplitude <= 0.15:
        parser.error('动画至少4帧，平移幅度应为0—0.15米之间的正数')
    if args.image:
        with Image.open(args.image) as image:
            rgb = np.asarray(image.convert('RGB').resize((160, 120), Image.Resampling.BILINEAR)).transpose(2, 0, 1)
        focal = args.focal if args.focal is not None else 131.25
        if not np.isfinite(focal) or focal <= 0:
            parser.error('焦距必须为有限正数')
        intrinsic = np.array([[focal, 0, 79.5], [0, focal, 59.5], [0, 0, 1]], dtype=np.float32)
        source_description = '自选照片；使用演示假定的针孔相机内参，不用于定量评测'
    else:
        data, manifest = load_split(args.data, 'val')
        if not 0 <= args.index < len(data['source_images']):
            parser.error('源图像编号超出验证集范围')
        rgb = data['source_images'][args.index]
        intrinsic = data['source_intrinsics'][args.index]
        source_description = str(data['sample_ids'][args.index])
    torch.set_num_threads(CPU_THREADS)
    torch.set_default_device('cpu')
    sys.path.insert(0, str(args.submission.resolve()))
    spec = importlib.util.spec_from_file_location('model', args.submission / 'model.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules['model'] = module
    spec.loader.exec_module(module)
    model = module.ViewSynthesizer()
    model.load_model(str((args.submission / 'model.pt').resolve()))
    camera_path = np.repeat(np.eye(4, dtype=np.float32)[None], args.frames, axis=0)
    phase = np.arange(args.frames) * 2 * np.pi / args.frames
    camera_path[:, 0, 3] = np.sin(phase) * args.amplitude
    camera_path[:, 1, 3] = (np.cos(phase) - 1) * args.amplitude * 0.15
    frames = []
    for start in range(0, args.frames, BATCH_SIZE):
        count = min(BATCH_SIZE, args.frames - start)
        images = torch.from_numpy(np.repeat(rgb[None], count, axis=0).astype(np.float32) / 255.0)
        intrinsics = torch.from_numpy(np.repeat(intrinsic[None], count, axis=0))
        transforms = torch.from_numpy(camera_path[start:start + count])
        with torch.no_grad():
            predictions = model.predict(images, intrinsics, intrinsics.clone(), transforms)
        predictions = validate_rgb_output(predictions, tuple(images.shape))
        for prediction in predictions:
            pixels = np.rint(prediction.transpose(1, 2, 0) * 255).astype(np.uint8)
            frames.append(Image.fromarray(pixels))
    args.output.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb.transpose(1, 2, 0)).save(args.output / 'source.png')
    frames[0].save(args.output / 'demo.gif', save_all=True, append_images=frames[1:], duration=100, loop=0)
    description = {'source': source_description, 'source_intrinsics': intrinsic.tolist(),
                   'target_intrinsics': intrinsic.tolist(), 'target_from_source': camera_path.tolist()}
    (args.output / 'demo_camera.json').write_text(json.dumps(description, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('动画：', (args.output / 'demo.gif').resolve())
    print('相机轨迹：', (args.output / 'demo_camera.json').resolve())


if __name__ == '__main__':
    main()
