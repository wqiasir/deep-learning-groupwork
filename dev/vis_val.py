# -*- coding: utf-8 -*-
"""可视化验证集渲染结果：目标图 / 复制源图 / 渲染图 三联对比 + 误差热图。"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SUBMIT = ROOT / '24050932吕展颜'
sys.path.insert(0, str(SUBMIT))
spec = importlib.util.spec_from_file_location('model', SUBMIT / 'model.py')
mod = importlib.util.module_from_spec(spec)
sys.modules['model'] = mod
spec.loader.exec_module(mod)

import numpy as np

with np.load(ROOT / 'depth_data' / 'val.npz', allow_pickle=False) as data:
    images = data['source_images'].astype(np.float32) / 255.0
    depths = data['source_depths']
    k_src = data['source_intrinsics'].astype(np.float32)
    k_tgt = data['target_intrinsics'].astype(np.float32)
    transform = data['target_from_source'].astype(np.float32)
    targets = data['target_images']

net = mod.DepthNet(pretrained=False)
state = torch.load(SUBMIT / 'model.pt', map_location='cpu', weights_only=True)
net.load_state_dict({k: v.float() for k, v in state.items()})
net.eval()

out_dir = Path(__file__).resolve().parent / 'vis'
out_dir.mkdir(exist_ok=True)
rows = []
indices = [0, 1, 5, 10]
mse_render, mse_copy = [], []
with torch.no_grad():
    for i in indices:
        img = torch.from_numpy(images[i:i + 1])
        depth = net(img)
        rendered = mod.project_to_target(img, depth, torch.from_numpy(k_src[i:i + 1]),
                                         torch.from_numpy(k_tgt[i:i + 1]),
                                         torch.from_numpy(transform[i:i + 1]))[0].numpy()
        target = targets[i].transpose(1, 2, 0) / 255.0
        source = images[i].transpose(1, 2, 0)
        rendered_hwc = rendered.transpose(1, 2, 0)
        mse_render.append(float(((rendered_hwc - target) ** 2).mean()))
        mse_copy.append(float(((source - target) ** 2).mean()))
        err = np.abs(rendered_hwc - target).mean(axis=2)
        err_heat = np.stack([err, 1 - err, 1 - err], axis=2)
        row = np.concatenate([source, target, rendered_hwc, err_heat], axis=1)
        rows.append(row)
        depth_vis = (np.clip(depth[0, 0].numpy(), 0.3, 5.0) - 0.3) / 4.7
        depth_row = np.stack([depth_vis] * 3, axis=2)
        depth_row = np.repeat(depth_row, 4, axis=1)
        rows.append(depth_row)
        print(f'样本 {i}: 渲染PSNR {-10*np.log10(mse_render[-1]):.2f}dB, 复制PSNR {-10*np.log10(mse_copy[-1]):.2f}dB, '
              f'深度范围 [{depth[0][depth[0]>0.05].min():.2f}, {depth[0].max():.2f}]m')

big = np.concatenate(rows, axis=0)
Image.fromarray((big * 255).astype(np.uint8)).resize((big.shape[1] * 2, big.shape[0] * 2), Image.Resampling.NEAREST).save(out_dir / 'val_compare.png')
print('平均渲染PSNR:', -10 * np.log10(np.mean(mse_render)), '复制:', -10 * np.log10(np.mean(mse_copy)))
print('可视化：', out_dir / 'val_compare.png')
