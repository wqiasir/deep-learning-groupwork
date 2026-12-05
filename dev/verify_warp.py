# -*- coding: utf-8 -*-
"""合成数据验证 project_to_target 的投影几何正确性。

位姿语义：X_target = target_from_source @ X_source，平移 t 为源相机中心在
目标相机坐标系中的坐标。t_x = +0.1 表示物体在目标坐标系中 x 增大 0.1，
静止物体在图像中向右移动 fx*t_x/z 个像素。
"""
import importlib.util
import sys
from pathlib import Path

import torch

SUBMIT = Path(__file__).resolve().parent.parent / '24050932吕展颜'
sys.path.insert(0, str(SUBMIT))
spec = importlib.util.spec_from_file_location('model', SUBMIT / 'model.py')
mod = importlib.util.module_from_spec(spec)
sys.modules['model'] = mod
spec.loader.exec_module(mod)

H, W = 60, 80
fx = fy = 100.0
cx, cy = 40.0, 30.0
k = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32)

cols = torch.arange(W, dtype=torch.float32).view(1, 1, 1, W)
depth = (2.0 + 1.5 * cols / W).repeat(2, 1, 1, 1)
image = torch.zeros(2, 3, H, W)
image[:, 0] = torch.linspace(0, 1, W).view(1, 1, W)
image[:, 1] = torch.linspace(1, 0, H).view(1, H, 1)

k_batch = k.unsqueeze(0).repeat(2, 1, 1)
identity = torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(2, 1, 1)

print('== 测试 1：恒等位姿下渲染应等于源图 ==')
out, _ = mod.project_to_target(image, depth, k_batch, k_batch.clone(), identity)
diff = (out - image).abs().max().item()
print(f'  最大偏差: {diff:.2e}', '通过' if diff < 1e-4 else '失败！')

print('== 测试 2：t_x=+0.1 时列 30（z≈2.5625）的物体应向右移动 fx*t/z≈3.9px ==')
shift = identity.clone()
shift[:, 0, 3] = 0.1
out, _ = mod.project_to_target(image, depth, k_batch, k_batch.clone(), shift)
expected_shift = fx * 0.1 / 2.5625
src_red = image[0, 0, 15, 30].item()
pred_red = out[0, 0, 15, 33].item()
print(f'  预期位移 {expected_shift:.2f}px；源列30红值 {src_red:.3f}，渲染列33红值 {pred_red:.3f}')
print('  通过' if abs(pred_red - src_red) < 0.03 else '失败！')

print('== 测试 3：视差随深度反比（t_x=+0.1：z=1 → +10px，z=4 → +2.5px） ==')
img = torch.zeros(1, 3, H, W)
img[0, 0, 30, 40] = 1.0
k1 = k_batch[:1]
shift1 = shift[:1]
results = {}
for name, d in (('z1', 1.0), ('z4', 4.0)):
    d_map = torch.full((1, 1, H, W), d)
    out, _ = mod.project_to_target(img, d_map, k1, k1.clone(), shift1)
    line = out[0, 0, 30]
    results[name] = float((line * torch.arange(W)).sum() / line.sum())
print(f"  z=1 亮点列 {results['z1']:.1f}（预期 ≈50.5）；z=4 亮点列 {results['z4']:.1f}（预期 ≈43.0）")
ok = results['z1'] > results['z4'] > 41
print('  通过（近处移动更多且方向一致）' if ok else '失败！')

print('== 测试 4：目标焦距 1.25 倍（恒等位姿）==')
k_big = k.clone()
k_big[0, 0] *= 1.25
k_big[1, 1] *= 1.25
out, _ = mod.project_to_target(image[:1], depth[:1], k_batch[:1], k_big.unsqueeze(0), identity[:1])
pred_red = out[0, 0, 15, 28].item()
print(f'  预期目标列28红值 ≈0.384；实测 {pred_red:.3f}')
print('  通过' if abs(pred_red - 0.384) < 0.02 else '失败！')
