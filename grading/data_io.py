"""读取并校验课程源/目标图像对与相机参数。"""
import hashlib
import json
from pathlib import Path
import numpy as np


def load_split(data_dir, split='test'):
    data_dir = Path(data_dir).resolve()
    manifest_path = data_dir / 'manifest.json'
    if not manifest_path.is_file():
        raise FileNotFoundError('缺少 depth_data/manifest.json，请先准备课程数据')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('format') != 'single-image-view-npz-v1':
        raise ValueError('数据格式不符；旧版单目深度数据不能用于新视角评测')
    entry = manifest['splits'][split]
    path = (data_dir / entry['file']).resolve()
    if path.parent != data_dir:
        raise ValueError('数据文件必须位于课程数据目录内')
    with path.open('rb') as source:
        if hashlib.file_digest(source, 'sha256').hexdigest() != entry['sha256']:
            raise ValueError('课程数据校验失败，请重新获取完整数据包')
    with np.load(path, allow_pickle=False) as source:
        arrays = {name: source[name] for name in source.files}
    count, height, width = entry['count'], manifest['height'], manifest['width']
    if count <= 0 or min(height, width) < 11:
        raise ValueError('图像数量或尺寸无效')
    for name in ('source_images', 'target_images'):
        array = arrays[name]
        if array.dtype != np.uint8 or array.shape != (count, 3, height, width):
            raise ValueError('源/目标 RGB 图像数量、形状或类型无效')
    for name in ('source_intrinsics', 'target_intrinsics'):
        matrix = arrays[name]
        if matrix.shape != (count, 3, 3) or not np.isfinite(matrix).all():
            raise ValueError('相机内参数量或数值无效')
        if not (np.all(matrix[:, 0, 0] > 0) and np.all(matrix[:, 1, 1] > 0)
                and np.allclose(matrix[:, 2], [0, 0, 1])
                and np.all(np.abs(np.linalg.det(matrix)) > 1e-12)):
            raise ValueError('相机内参矩阵无效')
    matrix = arrays['target_from_source']
    if matrix.shape != (count, 4, 4) or not np.isfinite(matrix).all():
        raise ValueError('相对位姿数量或数值无效')
    rotations = matrix[:, :3, :3]
    if not (np.allclose(matrix[:, 3], [0, 0, 0, 1])
            and np.allclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1e-4)
            and np.allclose(np.linalg.det(rotations), 1, atol=1e-4)):
        raise ValueError('相对位姿必须是有效的刚体变换')
    ids = arrays['sample_ids']
    if ids.shape != (count,) or len(set(ids.tolist())) != count:
        raise ValueError('样本标识无效或存在重复图像对')
    if 'source_depths' in arrays and arrays['source_depths'].shape != (count, height, width):
        raise ValueError('辅助真实深度的形状无效')
    return arrays, manifest
