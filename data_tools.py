"""将 TUM RGB-D 序列整理为源图像、相机参数与真实目标视角图像。"""
import argparse
from bisect import bisect_left
import hashlib
import json
from pathlib import Path
import tarfile
import tempfile

import numpy as np
from PIL import Image


def read_timestamps(path):
    result = []
    for line in path.read_text(encoding='utf-8').splitlines():
        fields = line.split('#', 1)[0].split()
        if fields:
            result.append((float(fields[0]), fields[1]))
    return sorted(result)


def paired_frames(root, tolerance):
    rgb = read_timestamps(root / 'rgb.txt')
    depth = read_timestamps(root / 'depth.txt')
    timestamps = [item[0] for item in depth]
    used = set()
    pairs = []
    for stamp, color_path in rgb:
        index = bisect_left(timestamps, stamp)
        candidates = [j for j in (index - 1, index) if 0 <= j < len(depth) and j not in used]
        if not candidates:
            continue
        closest = min(candidates, key=lambda j: abs(timestamps[j] - stamp))
        if abs(timestamps[closest] - stamp) <= tolerance:
            used.add(closest)
            pairs.append((color_path, depth[closest][1]))
    return pairs


def read_poses(path):
    poses = []
    for line in path.read_text(encoding='utf-8').splitlines():
        fields = line.split('#', 1)[0].split()
        if not fields:
            continue
        values = np.asarray(fields, dtype=np.float64)
        if len(values) != 8 or not np.isfinite(values).all():
            raise ValueError('真实位姿文件格式无效')
        quaternion = values[4:8]
        norm = np.linalg.norm(quaternion)
        if norm < 1e-12:
            raise ValueError('真实位姿四元数无效')
        x, y, z, w = quaternion / norm
        matrix = np.eye(4)
        matrix[:3, :3] = [
            [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
            [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
            [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
        ]
        matrix[:3, 3] = values[1:4]
        poses.append((values[0], matrix))
    return sorted(poses, key=lambda value: value[0])


def resized_intrinsics(original_size, width, height):
    # TUM 推荐的 ROS 默认针孔参数；按像素中心约定缩放到课程图像尺寸。
    sx, sy = width / original_size[0], height / original_size[1]
    return np.asarray([[525 * sx, 0, 320 * sx - 0.5],
                       [0, 525 * sy, 240 * sy - 0.5], [0, 0, 1]], dtype=np.float32)


def read_sequence(source, args, limit):
    with tempfile.TemporaryDirectory(prefix='view-prepare-') as temporary:
        if source.is_file():
            with tarfile.open(source, 'r:*') as archive:
                archive.extractall(temporary, filter='data')
            candidates = [p.parent for p in Path(temporary).rglob('rgb.txt') if (p.parent / 'depth.txt').is_file()]
            if len(candidates) != 1:
                raise ValueError(f'{source.name} 中应只有一个 RGB-D 序列')
            root = candidates[0]
        else:
            root = source
        pairs = paired_frames(root, args.tolerance)
        if not pairs:
            raise ValueError(f'{source} 没有可关联的 RGB-D 图片')
        poses = read_poses(root / 'groundtruth.txt')
        timestamps = [item[0] for item in poses]
        frames = []
        for color_path, depth_path in pairs:
            stamp = float(Path(color_path).stem)
            index = bisect_left(timestamps, stamp)
            candidates = [j for j in (index - 1, index) if 0 <= j < len(poses)]
            if not candidates:
                continue
            closest = min(candidates, key=lambda j: abs(timestamps[j] - stamp))
            if abs(timestamps[closest] - stamp) <= args.tolerance:
                frames.append((color_path, depth_path, poses[closest][1]))
        view_pairs = []
        for index in range(len(frames) - args.pair_gap):
            first, second = frames[index], frames[index + args.pair_gap]
            transform = np.linalg.solve(second[2], first[2])
            translation = np.linalg.norm(transform[:3, 3])
            angle = np.degrees(np.arccos(np.clip((np.trace(transform[:3, :3]) - 1) / 2, -1, 1)))
            if args.min_translation <= translation <= args.max_translation and angle <= args.max_rotation:
                view_pairs.append((first, second, transform))
        if not view_pairs:
            raise ValueError(f'{source} 没有符合运动范围的图像对')
        indices = np.linspace(0, len(view_pairs) - 1, min(limit, len(view_pairs)), dtype=np.int64)
        output = {name: [] for name in ('source_images', 'target_images', 'source_depths',
                                       'source_intrinsics', 'target_intrinsics', 'target_from_source', 'sample_ids')}
        for index in indices:
            first, second, transform = view_pairs[int(index)]
            color_file, depth_file = (root / first[0]).resolve(), (root / first[1]).resolve()
            target_file = (root / second[0]).resolve()
            if not all(path.is_relative_to(root.resolve()) for path in (color_file, depth_file, target_file)):
                raise ValueError('时间戳清单中的图片路径不得超出序列目录')
            with Image.open(color_file) as image:
                source_k = resized_intrinsics(image.size, args.width, args.height)
                rgb = np.asarray(image.convert('RGB').resize((args.width, args.height), Image.Resampling.BILINEAR))
            with Image.open(target_file) as image:
                target_k = resized_intrinsics(image.size, args.width, args.height)
                target_rgb = np.asarray(image.convert('RGB').resize((args.width, args.height), Image.Resampling.BILINEAR))
            with Image.open(depth_file) as image:
                values = np.asarray(image)
                if values.dtype.kind not in 'iu' or values.max() <= 255:
                    raise ValueError('应使用官方16位原始深度 PNG，而非深度可视化图片')
                depth = np.asarray(image.resize((args.width, args.height), Image.Resampling.NEAREST), dtype=np.float32) / 5000.0
            valid = np.isfinite(depth) & (depth > args.min_depth) & (depth < args.max_depth)
            if not valid.any():
                continue
            output['source_images'].append(rgb.transpose(2, 0, 1))
            output['target_images'].append(target_rgb.transpose(2, 0, 1))
            output['source_depths'].append(depth)
            output['source_intrinsics'].append(source_k)
            output['target_intrinsics'].append(target_k)
            output['target_from_source'].append(transform.astype(np.float32))
            output['sample_ids'].append(root.name + '/' + first[0] + '->' + second[0])
        if not output['source_images']:
            raise ValueError(f'{source} 没有有效深度样本')
        return {name: np.asarray(values) for name, values in output.items()}, root.name


def main(argv=None):
    parser = argparse.ArgumentParser(description='整理单图像新视角生成数据')
    for split in ('train', 'val', 'test'):
        parser.add_argument('--' + split + '-sequence', action='append', type=Path, required=True,
                            help='解压后的序列目录或官方 tgz 文件；可重复指定')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'depth_data')
    parser.add_argument('--height', type=int, default=120)
    parser.add_argument('--width', type=int, default=160)
    parser.add_argument('--max-train', type=int, default=384, help='每个训练序列最多保留的图像对数')
    parser.add_argument('--max-val', type=int, default=96)
    parser.add_argument('--max-test', type=int, default=96)
    parser.add_argument('--tolerance', type=float, default=0.02)
    parser.add_argument('--min-depth', type=float, default=0.1)
    parser.add_argument('--max-depth', type=float, default=10.0)
    parser.add_argument('--pair-gap', type=int, default=8)
    parser.add_argument('--min-translation', type=float, default=0.01)
    parser.add_argument('--max-translation', type=float, default=0.15)
    parser.add_argument('--max-rotation', type=float, default=15.0)
    parser.add_argument('--version', default='tum-view-course-v1')
    args = parser.parse_args(argv)
    if min(args.height, args.width) < 11 or min(args.max_train, args.max_val, args.max_test, args.pair_gap) <= 0:
        parser.error('图像尺寸及样本上限必须为正数')
    if not (np.isfinite([args.min_depth, args.max_depth, args.tolerance]).all()
            and 0 < args.min_depth < args.max_depth and args.tolerance > 0):
        parser.error('深度范围或时间关联容差无效')
    if not (np.isfinite([args.min_translation, args.max_translation, args.max_rotation]).all()
            and 0 < args.min_translation < args.max_translation and 0 < args.max_rotation < 180):
        parser.error('相机运动范围无效')
    sources = [p.resolve() for split in ('train', 'val', 'test') for p in getattr(args, split + '_sequence')]
    if len(set(sources)) != len(sources):
        parser.error('不同集合不得重复使用同一个采集序列')
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        'format': 'single-image-view-npz-v1', 'version': args.version,
        'source': 'TUM RGB-D benchmark', 'license': 'CC BY 4.0',
        'source_url': 'https://cvg.cit.tum.de/data/datasets/rgbd-dataset',
        'height': args.height, 'width': args.width, 'depth_unit': 'metre',
        'min_depth': args.min_depth, 'max_depth': args.max_depth,
        'association_tolerance_seconds': args.tolerance, 'splits': {},
        'camera_model': 'pinhole; ROS default intrinsics scaled with pixel-centre convention',
        'pose_convention': 'X_target = target_from_source @ X_source; right,down,forward; metres',
        'pair_gap': args.pair_gap, 'min_translation_metres': args.min_translation,
        'max_translation_metres': args.max_translation, 'max_rotation_degrees': args.max_rotation,
    }
    seen_sequences = set()
    for split in ('train', 'val', 'test'):
        batches, names = [], []
        for source in getattr(args, split + '_sequence'):
            batch, sequence = read_sequence(source.resolve(), args, getattr(args, 'max_' + split))
            if sequence in seen_sequences:
                raise ValueError(f'采集序列 {sequence} 被重复使用，不能跨集合划分')
            seen_sequences.add(sequence)
            batches.append(batch)
            names.append(sequence)
        path = args.output / (split + '.npz')
        arrays = {name: np.concatenate([batch[name] for batch in batches]) for name in batches[0]}
        np.savez_compressed(path, **arrays)
        with path.open('rb') as source:
            checksum = hashlib.file_digest(source, 'sha256').hexdigest()
        count = len(arrays['sample_ids'])
        manifest['splits'][split] = {'file': path.name, 'sha256': checksum, 'count': count, 'sequences': names}
        print(f'{split}：{count} 对图像，序列：' + '、'.join(names))
    (args.output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('数据目录：', args.output.resolve())


if __name__ == '__main__':
    main()
