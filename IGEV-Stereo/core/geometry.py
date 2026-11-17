import torch
import torch.nn.functional as F
from core.utils.utils import bilinear_sampler


def _avg_pool_width_by_two(tensor):
    """对相邻水平方向样本求均值，先裁成偶数宽以匹配 stride-2 的向下取整尺寸。"""
    # 部署时 ONNX Runtime CUDA/cuDNN 曾无法执行展平后形如 [81920, 1, 1, 320] 的 AveragePool。
    # 用相邻元素均值等价替代 avg_pool2d(kernel_size=[1, 2], stride=[1, 2])，绕开该池化执行路径。
    # 若输入宽度为奇数，先丢弃最右侧无法配对的元素，保持池化输出为 floor(W / 2)。
    even_width = tensor.shape[-1] // 2 * 2
    # 分别取偶数列和后继奇数列，保证每对采样只沿图像宽度相邻。
    left = tensor[..., :even_width:2]
    right = tensor[..., 1:even_width:2]
    # 两个相邻样本求平均，等价于宽度方向 kernel=2、stride=2 的平均池化。
    return (left + right) * 0.5


class Combined_Geo_Encoding_Volume:
    def __init__(self, init_fmap1, init_fmap2, geo_volume, num_levels=2, radius=4):
        self.num_levels = num_levels
        self.radius = radius
        self.geo_volume_pyramid = []
        self.init_corr_pyramid = []

        # all pairs correlation
        init_corr = Combined_Geo_Encoding_Volume.corr(init_fmap1, init_fmap2)

        b, h, w, _, w2 = init_corr.shape
        b, c, d, h, w = geo_volume.shape
        geo_volume = geo_volume.permute(0, 3, 4, 1, 2).reshape(b*h*w, c, 1, d)

        init_corr = init_corr.reshape(b*h*w, 1, 1, w2)
        self.geo_volume_pyramid.append(geo_volume)
        self.init_corr_pyramid.append(init_corr)
        # 显式实现原 avg_pool2d，以固定奇数长度时丢弃未配对末列的行为，确保每层尺寸与后续按 2**i 缩放的查询坐标一致。
        for i in range(self.num_levels-1):
            geo_volume = _avg_pool_width_by_two(geo_volume)
            self.geo_volume_pyramid.append(geo_volume)

        # 初始相关向量也按相同规则降采样，使其每一级都与几何编码体的查询尺度严格对齐。
        for i in range(self.num_levels-1):
            init_corr = _avg_pool_width_by_two(init_corr)
            self.init_corr_pyramid.append(init_corr)




    def __call__(self, disp, coords):
        r = self.radius
        b, _, h, w = disp.shape
        out_pyramid = []
        for i in range(self.num_levels):
            geo_volume = self.geo_volume_pyramid[i]
            dx = torch.linspace(-r, r, 2*r+1)
            dx = dx.view(1, 1, 2*r+1, 1).to(disp.device)
            x0 = dx + disp.reshape(b*h*w, 1, 1, 1) / 2**i
            y0 = torch.zeros_like(x0)

            disp_lvl = torch.cat([x0,y0], dim=-1)
            geo_volume = bilinear_sampler(geo_volume, disp_lvl)
            geo_volume = geo_volume.view(b, h, w, -1)

            init_corr = self.init_corr_pyramid[i]
            init_x0 = coords.reshape(b*h*w, 1, 1, 1)/2**i - disp.reshape(b*h*w, 1, 1, 1) / 2**i + dx
            init_coords_lvl = torch.cat([init_x0,y0], dim=-1)
            init_corr = bilinear_sampler(init_corr, init_coords_lvl)
            init_corr = init_corr.view(b, h, w, -1)

            out_pyramid.append(geo_volume)
            out_pyramid.append(init_corr)
        out = torch.cat(out_pyramid, dim=-1)
        return out.permute(0, 3, 1, 2).contiguous().float()

    
    @staticmethod
    def corr(fmap1, fmap2):
        B, D, H, W1 = fmap1.shape
        _, _, _, W2 = fmap2.shape
        fmap1 = fmap1.view(B, D, H, W1)
        fmap2 = fmap2.view(B, D, H, W2)
        corr = torch.einsum('aijk,aijh->ajkh', fmap1, fmap2)
        corr = corr.reshape(B, H, W1, 1, W2).contiguous()
        return corr