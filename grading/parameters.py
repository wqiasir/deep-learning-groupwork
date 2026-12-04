"""统计公开的实际预测网络，包括冻结及 PyTorch 内置量化层的参数。"""
def count_parameters(network):
    import torch
    if not isinstance(network, torch.nn.Module):
        raise ValueError('load_model 后须将实际预测网络保存为 self.network（torch.nn.Module）')
    total = sum(p.numel() for p in network.parameters())
    # 内置量化 Conv/Linear 将权重移入 packed storage，不再出现在 parameters()。
    for layer in network.modules():
        if type(layer).__module__.startswith(('torch.ao.nn.quantized.', 'torch.nn.quantized.')):
            weight = getattr(layer, 'weight', None)
            if callable(weight):
                tensor = weight()
                if not isinstance(tensor, torch.Tensor):
                    raise ValueError('无法自动统计量化权重')
                total += tensor.numel()
                bias = getattr(layer, 'bias', None)
                tensor = bias() if callable(bias) else None
                if tensor is not None:
                    total += tensor.numel()
    return total
