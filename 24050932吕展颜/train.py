"""深度估计与视角渲染训练脚本（24050932 吕展颜）。

三阶段训练流程（课程对训练时长不设上限，实际耗时记录在 train.log）：
  阶段 1（深度监督）：DepthNet 以课程真实深度为监督训练（log-L1 + 多尺度梯度损失），
    ImageNet 预训练 MobileNetV3-small 编码器低学习率微调；
  阶段 2（光度端到端微调）：以「渲染图 vs 真实目标图」的 L1 光度损失为主、深度监督
    为正则（0.3 权重），微调 DepthNet 使深度最优服务于渲染；
  阶段 3（精修网络）：冻结 DepthNet，训练轻量 RefineNet 学习残差修正
    （填补遮挡空洞、清理边缘锯齿），损失为精修图 vs 真实目标图的 L1。

运行（在学号姓名文件夹内执行）：
    python train.py
    python train.py --extra-data ../dev/extra_desk2.npz ../dev/extra_room.npz
    python train.py --skip-to-refine          # 只重训精修网络（需已有 model.pt）
"""
import argparse
import json
import math
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import DEPTH_MAX, DepthNet, RefineNet, project_to_target

DATA_DEFAULT = Path(__file__).resolve().parent.parent / 'depth_data'
LOG_FILE = 'train.log'
MODEL_FILE = 'model.pt'


class Logger:
    def __init__(self, path, mode='w'):
        self._fh = open(path, mode, encoding='utf-8', buffering=1)

    def __call__(self, msg=''):
        print(msg, flush=True)
        self._fh.write(msg + '\n')

    def close(self):
        self._fh.close()


def color_jitter(image):
    brightness = random.uniform(0.85, 1.15)
    contrast = random.uniform(0.85, 1.15)
    mean = image.mean(dim=(2, 3), keepdim=True)
    image = (image - mean) * contrast + mean
    image = image * brightness
    grey = image.mean(dim=1, keepdim=True)
    saturation = random.uniform(0.85, 1.15)
    image = (image - grey) * saturation + grey
    gamma = random.uniform(0.85, 1.2)
    return image.clamp(1e-4, 1.0).pow(gamma).clamp(0.0, 1.0)


def masked_log_l1(prediction, target, valid):
    diff = (torch.log(prediction.clamp_min(1e-4)) - torch.log(target.clamp_min(1e-4))).abs()
    return (diff * valid).sum() / valid.sum().clamp_min(1.0)


def gradient_loss(prediction, target, valid):
    total, count = 0.0, 0.0
    for scale in (1, 2, 4):
        if scale > 1:
            pred = F.avg_pool2d(prediction, scale)
            gt = F.avg_pool2d(target, scale)
            mask = F.avg_pool2d(valid, scale) > 0.99
        else:
            pred, gt, mask = prediction, target, valid > 0.5
        for axis in (2, 3):
            log_pred = torch.log(pred.clamp_min(1e-4))
            log_gt = torch.log(gt.clamp_min(1e-4))
            edge_pred = log_pred.roll(-1, dims=axis) - log_pred
            edge_gt = log_gt.roll(-1, dims=axis) - log_gt
            pair_valid = (mask & mask.roll(-1, dims=axis)).float()
            total = total + ((edge_pred - edge_gt).abs() * pair_valid).sum()
            count = count + pair_valid.sum()
    return total / count.clamp_min(1.0)


def load_npz(path, device):
    with np.load(path, allow_pickle=False) as source:
        data = {name: source[name] for name in source.files}
    entry = {
        'images': torch.from_numpy(data['source_images'].astype(np.float32) / 255.0).to(device),
        'depths': torch.from_numpy(data['source_depths'].astype(np.float32)).unsqueeze(1).to(device),
        'k_src': torch.from_numpy(data['source_intrinsics'].astype(np.float32)).to(device),
        'k_tgt': torch.from_numpy(data['target_intrinsics'].astype(np.float32)).to(device),
        'transform': torch.from_numpy(data['target_from_source'].astype(np.float32)).to(device),
        'targets': torch.from_numpy(data['target_images'].astype(np.float32) / 255.0).to(device),
    }
    entry['valid'] = ((entry['depths'] > 0.1) & (entry['depths'] < 10.0)).float()
    return entry


def merge_batches(*batches):
    keys = batches[0].keys()
    return {key: torch.cat([batch[key] for batch in batches], dim=0) for key in keys}


@torch.no_grad()
def render_psnr(net, batch, chunk=24):
    net.eval()
    mse_render, mse_copy, pixels = 0.0, 0.0, 0
    for start in range(0, len(batch['images']), chunk):
        end = min(start + chunk, len(batch['images']))
        images = batch['images'][start:end]
        depth = net(images)
        rendered, _ = project_to_target(images, depth, batch['k_src'][start:end],
                                        batch['k_tgt'][start:end], batch['transform'][start:end])
        target = batch['targets'][start:end]
        mse_render += float(((rendered - target) ** 2).sum())
        mse_copy += float(((images - target) ** 2).sum())
        pixels += target.numel()
    net.train()
    return -10.0 * math.log10(mse_render / pixels), -10.0 * math.log10(mse_copy / pixels)


def snapshot(net):
    return {k: v.detach().to('cpu', torch.float32).clone() for k, v in net.state_dict().items()}


def parse_args():
    parser = argparse.ArgumentParser(description='新视角生成三阶段训练')
    parser.add_argument('--data', type=Path, default=DATA_DEFAULT)
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--extra-data', type=Path, nargs='*', default=[], help='额外训练数据 npz（公开 TUM 序列）')
    parser.add_argument('--epochs', type=int, default=400, help='阶段 1 轮数')
    parser.add_argument('--photometric-epochs', type=int, default=100, help='阶段 2 轮数')
    parser.add_argument('--refine-epochs', type=int, default=60, help='阶段 3 轮数')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--encoder-lr', type=float, default=1e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--skip-to-refine', action='store_true', help='跳过阶段 1/2（需已有 model.pt）')
    parser.add_argument('--resume', action='store_true', help='从 best_depth.pt 与历史进度断点续训')
    parser.add_argument('--seed', type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    resume_available = args.resume and (out / 'best_depth.pt').is_file()
    log = Logger(out / LOG_FILE, mode='a' if resume_available else 'w')
    wall_start = datetime.now()
    t_start = time.monotonic()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    use_cuda = torch.cuda.is_available()
    device = torch.device('cuda:0' if use_cuda else 'cpu')
    if use_cuda:
        torch.backends.cudnn.benchmark = True

    log('=== 单张图像新视角生成：三阶段训练 ===')
    log(f'开始时间：{wall_start.strftime("%Y-%m-%d %H:%M:%S")}')
    log(f'设备：{("cuda:0 " + torch.cuda.get_device_name(0)) if use_cuda else "CPU"}')
    log(f'PyTorch：{torch.__version__}，随机种子：{args.seed}')
    log(f'流程：阶段1 深度监督 {args.epochs} 轮 → 阶段2 光度端到端微调 {args.photometric_epochs} 轮 '
        f'→ 阶段3 精修网络 {args.refine_epochs} 轮')

    train_course = load_npz(args.data / 'train.npz', device)
    train_batches = [train_course]
    if args.extra_data:
        for extra in args.extra_data:
            batch = load_npz(extra, device)
            train_batches.append(batch)
            log(f'额外训练数据：{Path(extra).name}，{len(batch["images"])} 对（来源：TUM RGB-D 公开数据，报告中注明）')
    train_data = merge_batches(*train_batches)
    val_data = load_npz(args.data / 'val.npz', device)
    log(f'数据：课程训练集 {len(train_course["images"])} 对 + 额外 {len(train_data["images"]) - len(train_course["images"])} 对 '
        f'= {len(train_data["images"])} 对；验证 {len(val_data["images"])} 对（仅监控/选优，不参与梯度更新）')

    net = DepthNet(pretrained=True).to(device)
    params = sum(p.numel() for p in net.parameters())
    encoder_params = [p for name, p in net.named_parameters() if name.startswith('encoder')]
    decoder_params = [p for name, p in net.named_parameters() if not name.startswith('encoder')]
    optimizer = torch.optim.AdamW([
        {'params': decoder_params, 'lr': args.lr},
        {'params': encoder_params, 'lr': args.encoder_lr},
    ], weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    log(f'模型：DepthNet 参数量 {params:,}；优化器 AdamW（decoder lr={args.lr}, '
        f'encoder lr={args.encoder_lr}, wd={args.weight_decay}）')

    history = {}
    best_psnr, best_epoch, best_state = -1.0, -1, None
    stage1_start, stage2_start = 1, 1
    refine_start = 1

    # ---------- 断点续训：载入 best 权重、历史进度与已完成阶段 ----------
    if resume_available:
        payload = torch.load(out / 'best_depth.pt', map_location='cpu', weights_only=True)
        net.load_state_dict({k: v.float() for k, v in payload.items()})
        history_path = out / 'train_history.json'
        if history_path.is_file():
            history = json.loads(history_path.read_text(encoding='utf-8'))
            stage1_done = len(history.get('阶段1-深度', []))
            stage2_done = len(history.get('阶段2-光度', []))
            if stage1_done > 0:
                stage1_start = min(stage1_done + 1, args.epochs)
            if stage2_done > 0:
                stage2_start = min(stage2_done + 1, args.photometric_epochs)
            psnr_values = [h['val_render_psnr'] for stage in history.values()
                           for h in stage if 'val_render_psnr' in h]
            if psnr_values:
                best_psnr = max(psnr_values)
        log(f'断点续训：已载入 best_depth.pt；阶段 1 从第 {stage1_start} 轮、'
            f'阶段 2 从第 {stage2_start} 轮继续（历史最佳验证渲染 PSNR {best_psnr:.2f} dB）')

    def save_best(net_obj):
        state = snapshot(net_obj)
        torch.save({k: v.contiguous().half() for k, v in state.items()},
                   out / 'best_depth.pt')
        return state

    def train_depth_stage(stage_name, epochs, photometric, data, start_epoch=1):
        nonlocal best_psnr, best_epoch, best_state
        for epoch in range(start_epoch, epochs + 1):
            net.train()
            t_epoch = time.monotonic()
            order = torch.randperm(len(data['images']), device=device)
            loss_sum, batch_count = 0.0, 0
            for start in range(0, len(order), args.batch_size):
                idx = order[start:start + args.batch_size]
                images = color_jitter(data['images'][idx])
                depth_gt = data['depths'][idx]
                valid = data['valid'][idx]
                depth_pred = net(images)
                if photometric:
                    rendered, _ = project_to_target(images, depth_pred, data['k_src'][idx],
                                                    data['k_tgt'][idx], data['transform'][idx])
                    loss = (F.l1_loss(rendered, data['targets'][idx])
                            + 0.3 * masked_log_l1(depth_pred, depth_gt, valid))
                else:
                    loss = (masked_log_l1(depth_pred, depth_gt, valid)
                            + 0.5 * gradient_loss(depth_pred, depth_gt, valid))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.detach())
                batch_count += 1
            scheduler.step()
            epoch_sec = time.monotonic() - t_epoch
            psnr_render, psnr_copy = render_psnr(net, val_data)
            marker = ''
            if psnr_render > best_psnr:
                best_psnr, best_epoch = psnr_render, epoch
                best_state = save_best(net)
                marker = ' *'
            history.setdefault(stage_name, []).append(
                {'epoch': epoch, 'loss': loss_sum / max(1, batch_count),
                 'val_render_psnr': psnr_render, 'val_copy_psnr': psnr_copy,
                 'seconds': round(epoch_sec, 2)})
            (out / 'train_history.json').write_text(
                json.dumps(history, ensure_ascii=False, indent=1), encoding='utf-8')
            log(f'[{stage_name} {epoch:03d}/{epochs}] loss={loss_sum / max(1, batch_count):.4f} '
                f'验证渲染PSNR={psnr_render:.2f}dB 复制源图PSNR={psnr_copy:.2f}dB '
                f'最佳={best_psnr:.2f}dB@{best_epoch}{marker} 本轮 {epoch_sec:.2f}s '
                f'累计 {time.monotonic() - t_start:.1f}s')

    if not args.skip_to_refine:
        # ---------- 阶段 1：深度监督 ----------
        log('-' * 72)
        log('阶段 1：深度监督训练')
        train_depth_stage('阶段1-深度', args.epochs, False, train_data, stage1_start)
        if best_state is None:
            best_state = snapshot(net)   # 断点续训时可能整段已轮完且无新的 best
        net.load_state_dict(best_state)
        log(f'阶段 1 结束：载入最佳权重（验证渲染 PSNR {best_psnr:.2f} dB @ 轮次 {best_epoch}）')

        # ---------- 阶段 2：光度端到端微调 ----------
        log('-' * 72)
        log('阶段 2：光度端到端微调（渲染 L1 为主，深度监督 0.3 权重正则）')
        for group, base in zip(optimizer.param_groups, (args.lr, args.encoder_lr)):
            group['lr'] = base * 0.25
        # 阶段 2 使用独立的余弦调度（按剩余轮数），避免沿用阶段 1 已耗尽的调度器导致 lr 反弹。
        optimizer.param_groups[0]['lr'] = args.lr * 0.25
        optimizer.param_groups[1]['lr'] = args.encoder_lr * 0.25
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, args.photometric_epochs - stage2_start + 1))
        train_depth_stage('阶段2-光度', args.photometric_epochs, True, train_data, stage2_start)
        net.load_state_dict(best_state)
        log(f'阶段 2 结束：载入最佳权重（验证渲染 PSNR {best_psnr:.2f} dB @ 轮次 {best_epoch}）')
        depth_state = snapshot(net)
    else:
        payload = torch.load(out / MODEL_FILE, map_location='cpu', weights_only=True)
        net.load_state_dict({k: v.float() for k, v in payload['depth'].items()})
        depth_state = snapshot(net)
        psnr_render, psnr_copy = render_psnr(net, val_data)
        best_psnr, best_epoch = psnr_render, 0
        log(f'跳过阶段 1/2，载入已有深度模型：验证渲染 PSNR {psnr_render:.2f} dB')

    # ---------- 阶段 3：精修网络 ----------
    log('-' * 72)
    log('阶段 3：精修网络训练（冻结 DepthNet，学习渲染残差修正）')
    net.load_state_dict(depth_state)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    refine = RefineNet().to(device)
    refine_params = sum(p.numel() for p in refine.parameters())
    refine_opt = torch.optim.AdamW(refine.parameters(), lr=5e-4, weight_decay=1e-4)
    refine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(refine_opt, T_max=args.refine_epochs)
    log(f'精修网络参数量 {refine_params:,}；AdamW lr=5e-4；输入 8 通道（渲染图+源图+归一化深度+覆盖掩码）')

    best_refine_psnr, best_refine_state = -1.0, None
    refine_start = 1
    if args.resume and (out / 'best_refine.pt').is_file():
        refine.load_state_dict(torch.load(out / 'best_refine.pt', map_location='cpu',
                                          weights_only=True))
        refine_records = history.get('阶段3-精修', [])
        if refine_records:
            best_refine_psnr = max(h['val_render_psnr'] for h in refine_records)
            refine_start = min(len(refine_records) + 1, args.refine_epochs)
        log(f'断点续训：载入 best_refine.pt，阶段 3 从第 {refine_start} 轮继续')
    for epoch in range(refine_start, args.refine_epochs + 1):
        refine.train()
        t_epoch = time.monotonic()
        order = torch.randperm(len(train_data['images']), device=device)
        loss_sum, batch_count = 0.0, 0
        for start in range(0, len(order), args.batch_size):
            idx = order[start:start + args.batch_size]
            with torch.no_grad():
                images = train_data['images'][idx]
                depth = net(images)
                rendered, covered = project_to_target(images, depth, train_data['k_src'][idx],
                                                      train_data['k_tgt'][idx],
                                                      train_data['transform'][idx])
            inputs = torch.cat([rendered, images, depth / DEPTH_MAX, covered.float()], dim=1)
            refined = (rendered + refine(inputs)).clamp(0.0, 1.0)
            loss = F.l1_loss(refined, train_data['targets'][idx])
            refine_opt.zero_grad(set_to_none=True)
            loss.backward()
            refine_opt.step()
            loss_sum += float(loss.detach())
            batch_count += 1
        refine_sched.step()
        epoch_sec = time.monotonic() - t_epoch
        refine.eval()
        mse_render, mse_copy, pixels = 0.0, 0.0, 0
        with torch.no_grad():
            for start in range(0, len(val_data['images']), 24):
                end = min(start + 24, len(val_data['images']))
                images = val_data['images'][start:end]
                depth = net(images)
                rendered, covered = project_to_target(images, depth, val_data['k_src'][start:end],
                                                      val_data['k_tgt'][start:end],
                                                      val_data['transform'][start:end])
                inputs = torch.cat([rendered, images, depth / DEPTH_MAX, covered.float()], dim=1)
                refined = (rendered + refine(inputs)).clamp(0.0, 1.0)
                target = val_data['targets'][start:end]
                mse_render += float(((refined - target) ** 2).sum())
                mse_copy += float(((images - target) ** 2).sum())
                pixels += target.numel()
        psnr_render = -10.0 * math.log10(mse_render / pixels)
        psnr_copy = -10.0 * math.log10(mse_copy / pixels)
        marker = ''
        if psnr_render > best_refine_psnr:
            best_refine_psnr = psnr_render
            best_refine_state = snapshot(refine)
            torch.save({k: v.contiguous().half() for k, v in best_refine_state.items()},
                       out / 'best_refine.pt')
            marker = ' *'
        history.setdefault('阶段3-精修', []).append(
            {'epoch': epoch, 'loss': loss_sum / max(1, batch_count), 'seconds': round(epoch_sec, 2),
             'val_render_psnr': psnr_render})
        (out / 'train_history.json').write_text(
            json.dumps(history, ensure_ascii=False, indent=1), encoding='utf-8')
        log(f'[阶段3-精修 {epoch:03d}/{args.refine_epochs}] loss={loss_sum / max(1, batch_count):.4f} '
            f'验证精修PSNR={psnr_render:.2f}dB 复制源图PSNR={psnr_copy:.2f}dB '
            f'最佳={best_refine_psnr:.2f}dB{marker} 本轮 {epoch_sec:.2f}s '
            f'累计 {time.monotonic() - t_start:.1f}s')

    # ---------- 保存 ----------
    log('-' * 72)
    if best_refine_state is not None:
        refine.load_state_dict(best_refine_state)
    refine.eval()
    payload = {
        'depth': {k: v.contiguous().half() for k, v in depth_state.items()},
        'refine': {k: v.contiguous().half() for k, v in snapshot(refine).items()},
    }
    model_path = out / MODEL_FILE
    torch.save(payload, model_path)
    log(f'已保存模型：{model_path}（{model_path.stat().st_size:,} 字节，'
        f'含 DepthNet 与 RefineNet 的 float16 权重）')
    wall_end = datetime.now()
    total_sec = time.monotonic() - t_start
    log(f'开始时间：{wall_start.strftime("%Y-%m-%d %H:%M:%S")}，结束时间：{wall_end.strftime("%Y-%m-%d %H:%M:%S")}')
    log(f'训练总耗时：{total_sec:.1f} 秒（{total_sec / 60:.1f} 分钟，课程对训练时长不设上限）')
    log('=== 训练完成 ===')

    (out / 'train_history.json').write_text(json.dumps(history, ensure_ascii=False, indent=1),
                                            encoding='utf-8')
    log.close()


if __name__ == '__main__':
    main()
