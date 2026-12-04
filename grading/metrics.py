"""完整目标图像上的 RGB 指标；SSIM 使用11×11高斯窗与总体协方差。"""
import math
import numpy as np
import torch
import torch.nn.functional as F


def validate_rgb_output(predictions, shape):
    if isinstance(predictions, torch.Tensor):
        if predictions.device.type != 'cpu':
            raise ValueError('predict 应返回 CPU 上的预测结果')
        if not predictions.is_floating_point():
            raise ValueError('predict 应返回浮点 RGB 图像')
        predictions = predictions.detach().to(torch.float64).numpy()
    predictions = np.asarray(predictions)
    if predictions.shape != shape or predictions.dtype.kind != 'f':
        raise ValueError('predict 应返回形状 (N,3,H,W) 的浮点 RGB 图像')
    if not np.isfinite(predictions).all() or np.any((predictions < 0) | (predictions > 1)):
        raise ValueError('预测 RGB 必须为0—1之间的有限浮点数')
    return predictions


class ImageMetrics:
    def __init__(self):
        self.values = 0
        self.windows = 0
        self.squared_sum = 0.0
        self.absolute_sum = 0.0
        self.ssim_sum = 0.0
        x = torch.arange(11, dtype=torch.float64) - 5
        weights = torch.exp(-(x * x) / (2 * 1.5 ** 2))
        weights /= weights.sum()
        self.horizontal = weights.reshape(1, 1, 1, 11).repeat(3, 1, 1, 1)
        self.vertical = weights.reshape(1, 1, 11, 1).repeat(3, 1, 1, 1)

    def _blur(self, image):
        return F.conv2d(F.conv2d(image, self.horizontal, groups=3), self.vertical, groups=3)

    def update(self, predictions, target):
        predictions = validate_rgb_output(predictions, target.shape)
        if min(target.shape[-2:]) < 11:
            raise ValueError('SSIM 评测图像的高和宽不能小于11')
        prediction = torch.as_tensor(predictions, dtype=torch.float64)
        truth = torch.as_tensor(target, dtype=torch.float64)
        difference = prediction - truth
        self.values += difference.numel()
        self.squared_sum += float(torch.sum(difference * difference))
        self.absolute_sum += float(torch.sum(torch.abs(difference)))
        mean_p, mean_t = self._blur(prediction), self._blur(truth)
        variance_p = (self._blur(prediction * prediction) - mean_p * mean_p).clamp_min(0)
        variance_t = (self._blur(truth * truth) - mean_t * mean_t).clamp_min(0)
        covariance = self._blur(prediction * truth) - mean_p * mean_t
        numerator = (2 * mean_p * mean_t + 0.01 ** 2) * (2 * covariance + 0.03 ** 2)
        denominator = (mean_p * mean_p + mean_t * mean_t + 0.01 ** 2) * (variance_p + variance_t + 0.03 ** 2)
        similarities = (numerator / denominator).clamp(-1, 1)
        self.ssim_sum += float(similarities.sum())
        self.windows += similarities.numel()

    def result(self):
        if self.values == 0 or self.windows == 0:
            raise ValueError('没有可评测的图像')
        mse = self.squared_sum / self.values
        return {
            'mse': mse, 'mae': self.absolute_sum / self.values,
            'psnr_db': None if mse == 0 else -10 * math.log10(mse),
            'ssim': self.ssim_sum / self.windows,
        }
