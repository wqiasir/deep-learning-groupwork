"""学生实现：方法与模型结构自行确定，保留加载和预测接口。"""


class ViewSynthesizer:
    def load_model(self, path):
        # TODO：加载预测所需的信息，使模型能够在 CPU 上直接预测。
        # 实际预测网络须保存为 self.network（torch.nn.Module），评测程序据此统计参数量。
        raise NotImplementedError('请实现 load_model')

    def predict(self, images, source_intrinsics, target_intrinsics, target_from_source):
        # TODO：根据源图像和给定相机参数生成目标视角 RGB 图像。
        raise NotImplementedError('请实现 predict')
