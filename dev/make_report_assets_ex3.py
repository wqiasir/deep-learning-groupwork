# -*- coding: utf-8 -*-
"""生成实验报告可视化：训练曲线、渲染对比网格、demo 帧网格（图像 + demo.gif 帧）。"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SUBMIT = ROOT / '24050932吕展颜'
ASSETS = Path(__file__).resolve().parent / 'report_assets_ex3'
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

import importlib.util
import sys
sys.path.insert(0, str(SUBMIT))
spec = importlib.util.spec_from_file_location('model', SUBMIT / 'model.py')
mod = importlib.util.module_from_spec(spec)
sys.modules['model'] = mod
spec.loader.exec_module(mod)


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    # ---------- 1. 训练曲线 ----------
    history = json.loads((ROOT / 'dev' / 'ckpt' / 'train_history.json').read_text(encoding='utf-8'))
    fig, ax = plt.subplots(figsize=(9, 4.2))
    offset = 0
    colors = {'阶段1-深度': '#3b7dd8', '阶段2-光度': '#e08a1e', '阶段3-精修': '#2e9e5b'}
    for stage, records in history.items():
        xs = [r['epoch'] + offset for r in records]
        ys = [r['val_render_psnr'] for r in records]
        ax.plot(xs, ys, lw=1.2, color=colors.get(stage, 'gray'), label=stage)
        offset += len(records)
    ax.axhline(10.66, color='crimson', ls='--', lw=1.2, label='直接复制源图基线 10.66 dB')
    ax.set_xlabel('累计训练轮次'); ax.set_ylabel('验证渲染 PSNR (dB)')
    ax.set_title('三阶段训练的验证集渲染 PSNR')
    ax.grid(alpha=0.3); ax.legend(loc='lower right', fontsize=9)
    fig.tight_layout()
    fig.savefig(ASSETS / 'curves.png', dpi=130)
    plt.close(fig)
    print('curves.png')

    # ---------- 2. 渲染对比网格 ----------
    sys.path.insert(0, str(ROOT))
    import numpy as np
    with np.load(ROOT / 'depth_data' / 'val.npz', allow_pickle=False) as data:
        images = data['source_images'].astype(np.float32) / 255.0
        k_src = data['source_intrinsics'].astype(np.float32)
        k_tgt = data['target_intrinsics'].astype(np.float32)
        transform = data['target_from_source'].astype(np.float32)
        targets = data['target_images']

    net = mod.DepthNet(pretrained=False)
    payload = torch.load(SUBMIT / 'model.pt', map_location='cpu', weights_only=True)
    net.load_state_dict({k: v.float() for k, v in payload['depth'].items()})
    refine = mod.RefineNet()
    refine.load_state_dict({k: v.float() for k, v in payload['refine'].items()})
    net.eval(); refine.eval()

    rows = []
    indices = [0, 1, 4, 8, 12, 16]
    with torch.no_grad():
        for i in indices:
            img = torch.from_numpy(images[i:i + 1])
            depth = net(img)
            rendered, covered = mod.project_to_target(img, depth, torch.from_numpy(k_src[i:i + 1]),
                                                      torch.from_numpy(k_tgt[i:i + 1]),
                                                      torch.from_numpy(transform[i:i + 1]))
            inputs = torch.cat([rendered, img, depth / mod.DEPTH_MAX, covered.float()], dim=1)
            refined = (rendered + refine(inputs)).clamp(0, 1)[0].numpy()
            refined_hwc = refined.transpose(1, 2, 0)
            target = targets[i].transpose(1, 2, 0) / 255.0
            source = images[i].transpose(1, 2, 0)
            err = np.abs(refined_hwc - target).mean(axis=2, keepdims=True).repeat(3, axis=2) * 2
            depth_vis = np.clip((depth[0, 0].numpy() - 0.3) / 4.0, 0, 1)
            depth_vis = np.stack([depth_vis] * 3, axis=2)
            rows.append(np.concatenate([source, target, refined_hwc, np.clip(err, 0, 1), depth_vis], axis=1))
    big = np.concatenate(rows, axis=0)
    Image.fromarray((big * 255).astype(np.uint8)).resize(
        (big.shape[1] * 2, big.shape[0] * 2), Image.Resampling.NEAREST).save(ASSETS / 'render_grid.png')
    print('render_grid.png')

    # ---------- 3. demo 帧网格 ----------
    with Image.open(SUBMIT / 'demo.gif') as gif:
        frames = []
        for index in range(0, min(24, getattr(gif, 'n_frames', 1)), 6):
            gif.seek(index)
            frames.append(np.asarray(gif.convert('RGB')))
    mosaic = np.concatenate(frames, axis=1)
    Image.fromarray(mosaic).resize((mosaic.shape[1] * 2, mosaic.shape[0] * 2),
                                   Image.Resampling.NEAREST).save(ASSETS / 'demo_frames.png')
    print('demo_frames.png')


if __name__ == '__main__':
    main()
