"""单张图像新视角生成（24050932 吕展颜）。

方法概述：
1. 深度估计网络 DepthNet（ImageNet 预训练 MobileNetV3-small 编码器 + 自研 UNet 解码器）
   从源 RGB 回归度量深度（米），训练时使用课程数据提供的真实深度监督；
2. predict 时按给定相机参数做几何渲染：
   a) 源像素经 K_s^{-1} 与预测深度反投影到源相机坐标；
   b) 经 target_from_source 刚体变换到目标相机坐标；
   c) K_t 正向投影到目标像素，用 z-buffer（scatter 最小深度）建立目标深度图，
      未覆盖像素的深度用多轮近邻传播填充；
   d) 目标像素按填充后的深度反投影回源像素坐标，用双线性 grid_sample 采样源 RGB，
      得到目标视角图像。

使用的外部来源（已在报告中说明）：torchvision 的 MobileNetV3-small ImageNet 预训练权重
仅用于初始化深度编码器，其余结构自研、全部在课程数据上训练。

对外接口：
    ViewSynthesizer() -> load_model(path) -> predict(images, source_intrinsics,
        target_intrinsics, target_from_source)
输入 / 输出均为 CPU 上的 torch.float32 张量，图像像素值 0—1。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# 深度取值范围（米），真值有效范围为 (0.1, 10.0)。
DEPTH_MIN = 0.25
DEPTH_MAX = 10.0
# 正向投影时每个源像素向目标图 3×3 邻域扩散，减少细小空洞。
SPLAT_RADIUS = 1


def conv_bn_act(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class DepthNet(nn.Module):
    """轻量深度估计网络：ImageNet 预训练 MobileNetV3-small 编码器 + UNet 解码器。"""

    def __init__(self, pretrained=False):
        super().__init__()
        if pretrained:
            import torchvision
            self.encoder = torchvision.models.mobilenet_v3_small(
                weights=torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1).features
        else:
            import torchvision
            self.encoder = torchvision.models.mobilenet_v3_small(weights=None).features
        # 解码器：自底向上逐级上采样并与编码器跳跃特征融合。
        self.lat = conv_bn_act(576, 192)
        self.up3 = conv_bn_act(192 + 96, 128)
        self.up2 = conv_bn_act(128 + 40, 96)
        self.up1 = conv_bn_act(96 + 24, 64)
        self.mid = conv_bn_act(64, 48)
        self.head = nn.Conv2d(48, 1, kernel_size=3, padding=1)
        # 编码器抽头位置：对应 1/4、1/8、1/16 分辨率的跳跃特征。
        self.taps = (2, 5, 9, 12)

    def features(self, x):
        outputs, last = [], x
        for index, block in enumerate(self.encoder):
            last = block(last)
            if index in self.taps:
                outputs.append(last)
        return outputs

    def forward(self, x):
        tap1, tap2, tap3, tap4 = self.features(x)
        size2, size3, size4 = tap2.shape[-2:], tap3.shape[-2:], tap4.shape[-2:]
        z = self.lat(F.interpolate(tap4, size=size3, mode='bilinear', align_corners=False))
        z = self.up3(torch.cat([z, F.interpolate(tap3, size=size3, mode='bilinear', align_corners=False)], 1))
        z = F.interpolate(z, size=size2, mode='bilinear', align_corners=False)
        z = self.up2(torch.cat([z, F.interpolate(tap2, size=size2, mode='bilinear', align_corners=False)], 1))
        z = F.interpolate(z, size=tap1.shape[-2:], mode='bilinear', align_corners=False)
        z = self.up1(torch.cat([z, tap1], 1))
        z = F.interpolate(z, size=x.shape[-2:], mode='bilinear', align_corners=False)
        z = self.mid(z)
        logit = self.head(z)
        # log 空间参数化，保证深度为正且落在有效范围内。
        log_depth = math.log(DEPTH_MIN) + (math.log(DEPTH_MAX) - math.log(DEPTH_MIN)) * torch.sigmoid(logit)
        return torch.exp(log_depth).clamp(0.05, 20.0)


def pixel_grid(height, width, device):
    """像素中心连续坐标（0-indexed 像素中心为 j+0.5），返回 (1,1,H,W) 的 u、v。"""
    u = torch.arange(width, device=device, dtype=torch.float32).view(1, 1, 1, width) + 0.5
    v = torch.arange(height, device=device, dtype=torch.float32).view(1, 1, height, 1) + 0.5
    return u.expand(1, 1, height, width), v.expand(1, 1, height, width)


def project_to_target(images, depth, source_k, target_k, transform, fill_rounds=24):
    """把源 RGB 按预测深度投影到目标视角（z-buffer + 深度传播 + 反向扭曲）。

    images: (N,3,H,W)；depth: (N,1,H,W) 源深度（米）；
    source_k/target_k: (N,3,3)；transform: (N,4,4) 的 target_from_source。
    返回 (rendered, covered)：(N,3,H,W) 的 0—1 RGB 与 (N,1,H,W) 的覆盖掩码。
    """
    batch, _, height, width = images.shape
    device = images.device
    u_src, v_src = pixel_grid(height, width, device)

    # ---- 正向投影：源像素 -> 源相机坐标 -> 目标相机坐标 -> 目标像素 ----
    fx, fy = source_k[:, 0, 0].view(-1, 1, 1, 1), source_k[:, 1, 1].view(-1, 1, 1, 1)
    cx, cy = source_k[:, 0, 2].view(-1, 1, 1, 1), source_k[:, 1, 2].view(-1, 1, 1, 1)
    x_src = (u_src - cx) / fx
    y_src = (v_src - cy) / fy
    ray_src = torch.cat([x_src, y_src, torch.ones_like(x_src)], dim=1)          # (N,3,H,W)
    points_src = ray_src * depth                                                # 反投影到源相机坐标
    rotation = transform[:, :3, :3]                                             # (N,3,3)
    translation = transform[:, :3, 3].view(-1, 3, 1, 1)
    count, _, height_n, width_n = points_src.shape
    points_tgt = torch.bmm(rotation, points_src.reshape(count, 3, height_n * width_n))
    points_tgt = points_tgt.view(count, 3, height_n, width_n) + translation     # (N,3,H,W)
    fx_t = target_k[:, 0, 0].view(-1, 1, 1, 1)
    fy_t = target_k[:, 1, 1].view(-1, 1, 1, 1)
    cx_t = target_k[:, 0, 2].view(-1, 1, 1, 1)
    cy_t = target_k[:, 1, 2].view(-1, 1, 1, 1)
    z_tgt = points_tgt[:, 2:3, :, :].clamp_min(1e-6)
    u_tgt = fx_t * points_tgt[:, 0:1] / z_tgt + cx_t
    v_tgt = fy_t * points_tgt[:, 1:2] / z_tgt + cy_t
    col_tgt = torch.round(u_tgt - 0.5).long()
    row_tgt = torch.round(v_tgt - 0.5).long()
    # 位于目标相机后方的点（深度为负）不参与投影。
    in_bounds = ((col_tgt >= 0) & (col_tgt < width) & (row_tgt >= 0) & (row_tgt < height)
                 & (points_tgt[:, 2:3] > 1e-3))

    # ---- z-buffer：把每个源像素 splat 到目标 3×3 邻域，一次 scatter_reduce 取最小深度 ----
    # 使用 out-of-place 的 torch.scatter_reduce 以保持 autograd 图完整（阶段 2 光度微调
    # 需要损失对预测深度的梯度）。
    z_scatter = z_tgt.expand(batch, 1, height, width).reshape(batch, -1)
    cols_all, z_cols_all = [], []
    for dx in (-SPLAT_RADIUS, 0, SPLAT_RADIUS):
        for dy in (-SPLAT_RADIUS, 0, SPLAT_RADIUS):
            shifted_col = (col_tgt + dx).clamp(0, width - 1)
            shifted_row = (row_tgt + dy).clamp(0, height - 1)
            flat_index = (shifted_row * width + shifted_col).reshape(batch, -1)
            inside_flat = in_bounds.expand(batch, 1, height, width).reshape(batch, -1)
            cols_all.append(flat_index)
            z_cols_all.append(torch.where(inside_flat, z_scatter,
                                          torch.full_like(z_scatter, float('inf'))))
    indices = torch.cat(cols_all, dim=1)
    z_values = torch.cat(z_cols_all, dim=1)
    z_init = torch.full((batch, height * width), float('inf'), device=device)
    z_flat = torch.scatter_reduce(z_init, 1, indices, z_values, reduce='amin', include_self=True)
    z_buffer = z_flat.view(batch, 1, height, width)
    covered = torch.isfinite(z_buffer)
    z_buffer = torch.where(covered, z_buffer, torch.full_like(z_buffer, 1e6))

    # ---- 未覆盖像素的深度近邻传播（多轮 3×3 最小值扩散） ----
    for _ in range(fill_rounds):
        if bool(covered.all()):
            break
        padded = F.pad(z_buffer, (1, 1, 1, 1), value=1e6)
        neighbourhood = torch.cat([
            padded[:, :, 0:height, 0:width], padded[:, :, 0:height, 1:width + 1],
            padded[:, :, 0:height, 2:width + 2], padded[:, :, 1:height + 1, 0:width],
            padded[:, :, 1:height + 1, 2:width + 2], padded[:, :, 2:height + 2, 0:width],
            padded[:, :, 2:height + 2, 1:width + 1], padded[:, :, 2:height + 2, 2:width + 2]], dim=1)
        neighbourhood = neighbourhood.amin(dim=1, keepdim=True)
        newly = (~covered) & (neighbourhood < 1e6)
        z_buffer = torch.where(newly, neighbourhood, z_buffer)
        covered = covered | newly

    # ---- 反向扭曲：目标像素按填充深度反投影回源像素，双线性采样源 RGB ----
    fx_t, fy_t = target_k[:, 0, 0].view(-1, 1, 1, 1), target_k[:, 1, 1].view(-1, 1, 1, 1)
    cx_t, cy_t = target_k[:, 0, 2].view(-1, 1, 1, 1), target_k[:, 1, 2].view(-1, 1, 1, 1)
    x_tgt = (u_src - cx_t) / fx_t
    y_tgt = (v_src - cy_t) / fy_t
    ray_tgt = torch.cat([x_tgt, y_tgt, torch.ones_like(x_tgt)], dim=1) * z_buffer
    inv_rotation = transform[:, :3, :3].transpose(1, 2)                         # (N,3,3)
    inv_translation = -torch.bmm(inv_rotation, transform[:, :3, 3].unsqueeze(-1))  # (N,3,1)
    points_src_back = torch.bmm(inv_rotation, ray_tgt.reshape(count, 3, height * width))
    points_src_back = points_src_back.view(count, 3, height, width) + inv_translation.view(-1, 3, 1, 1)
    z_src_back = points_src_back[:, 2:3].clamp_min(1e-6)
    fx_s, fy_s = source_k[:, 0, 0].view(-1, 1, 1, 1), source_k[:, 1, 1].view(-1, 1, 1, 1)
    cx_s, cy_s = source_k[:, 0, 2].view(-1, 1, 1, 1), source_k[:, 1, 2].view(-1, 1, 1, 1)
    u_back = fx_s * points_src_back[:, 0:1] / z_src_back + cx_s
    v_back = fy_s * points_src_back[:, 1:2] / z_src_back + cy_s
    grid_x = 2.0 * u_back / width - 1.0
    grid_y = 2.0 * v_back / height - 1.0
    grid = torch.stack([grid_x, grid_y], dim=-1).squeeze(1)                     # (N,H,W,2)
    rendered = F.grid_sample(images, grid, mode='bilinear', padding_mode='border',
                             align_corners=False)
    # 极少数极端像素仍可能超出 0—1（border 采样不会，但保持稳健）。
    return rendered.clamp(0.0, 1.0), covered


class RefineNet(nn.Module):
    """轻量精修网络：根据渲染结果、源图、归一化深度与覆盖掩码预测残差修正。"""

    def __init__(self):
        super().__init__()
        self.in_conv = conv_bn_act(8, 32)
        self.down = nn.Sequential(nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
                                  nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.mid = conv_bn_act(64, 64)
        self.up = nn.Sequential(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                                conv_bn_act(64, 32))
        self.head = nn.Conv2d(32, 3, kernel_size=3, padding=1)

    def forward(self, x):
        z = self.in_conv(x)
        z = self.down(z)
        z = self.mid(z)
        z = self.up(z)
        return self.head(z)


class NetworkBundle(nn.Module):
    """把全部预测网络注册为子模块（评测据此统计参数量）。"""

    def __init__(self, depth, refine=None):
        super().__init__()
        self.depth = depth
        self.refine = refine


class ViewSynthesizer:
    """评测接口：加载 DepthNet 并按给定相机参数渲染目标视角。"""

    def __init__(self):
        self.network = None

    def load_model(self, path):
        payload = torch.load(path, map_location='cpu', weights_only=True)
        depth = DepthNet(pretrained=False)
        depth.load_state_dict({key: value.detach().to(torch.float32)
                               for key, value in payload['depth'].items()}, strict=True)
        refine = RefineNet()
        if 'refine' in payload:
            refine.load_state_dict({key: value.detach().to(torch.float32)
                                    for key, value in payload['refine'].items()}, strict=True)
        else:
            refine = None
        bundle = NetworkBundle(depth, refine)
        bundle.eval()
        self.network = bundle
        return self

    def predict(self, images, source_intrinsics, target_intrinsics, target_from_source):
        with torch.no_grad():
            depth = self.network.depth(images)
            rendered, covered = project_to_target(images, depth, source_intrinsics,
                                                  target_intrinsics, target_from_source)
            if self.network.refine is not None:
                inputs = torch.cat([rendered, images, depth / DEPTH_MAX,
                                    covered.to(torch.float32)], dim=1)
                rendered = (rendered + self.network.refine(inputs)).clamp(0.0, 1.0)
        return rendered
