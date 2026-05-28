

import torch
import torch.nn as nn
import torch.nn.functional as nnf
from .MICCAI import Encoder_wave, TransformerBlock, DA_Block, ChannelAttention, NFFBlock, Encoder_wavelet

import numpy as np
from torch.distributions.normal import Normal
from .WiNet import *


class SpatialTransformer(nn.Module):
    """
    N-D Spatial Transformer
    """

    def __init__(self, size, mode='bilinear'):
        super().__init__()

        self.mode = mode

        # create sampling grid
        vectors = [torch.arange(0, s) for s in size]
        grids = torch.meshgrid(vectors)
        grid = torch.stack(grids)
        grid = torch.unsqueeze(grid, 0)
        grid = grid.type(torch.FloatTensor)

        # registering the grid as a buffer cleanly moves it to the GPU, but it also
        # adds it to the state dict. this is annoying since everything in the state dict
        # is included when saving weights to disk, so the model files are way bigger
        # than they need to be. so far, there does not appear to be an elegant solution.
        # see: https://discuss.pytorch.org/t/how-to-register-buffer-without-polluting-state-dict
        self.register_buffer('grid', grid)

    def forward(self, src, flow):
        # new locations
        new_locs = self.grid + flow
        shape = flow.shape[2:]

        # need to normalize grid values to [-1, 1] for resampler
        for i in range(len(shape)):
            new_locs[:, i, ...] = 2 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)

        # move channels dim to last position
        # also not sure why, but the channels need to be reversed
        if len(shape) == 2:
            new_locs = new_locs.permute(0, 2, 3, 1)
            new_locs = new_locs[..., [1, 0]]
        elif len(shape) == 3:
            new_locs = new_locs.permute(0, 2, 3, 4, 1)
            new_locs = new_locs[..., [2, 1, 0]]

        return nnf.grid_sample(src, new_locs, align_corners=True, mode=self.mode)


class VecInt(nn.Module):
    """
    Integrates a vector field via scaling and squaring.
    """

    def __init__(self, inshape, nsteps=7):
        super().__init__()

        assert nsteps >= 0, 'nsteps should be >= 0, found: %d' % nsteps
        self.nsteps = nsteps
        self.scale = 1.0 / (2 ** self.nsteps)
        self.transformer = SpatialTransformer(inshape)

    def forward(self, vec):
        vec = vec * self.scale
        for _ in range(self.nsteps):
            vec = vec + self.transformer(vec, vec)
        return vec


class ResizeTransform(nn.Module):

    def __init__(self, vel_resize, ndims):
        super().__init__()
        self.factor = 1.0 / vel_resize
        self.mode = 'linear'
        if ndims == 2:
            self.mode = 'bi' + self.mode
        elif ndims == 3:
            self.mode = 'tri' + self.mode

    def forward(self, x):
        if self.factor < 1:
            # resize first to save memory
            x = nnf.interpolate(x, align_corners=True, scale_factor=self.factor, mode=self.mode)
            x = self.factor * x

        elif self.factor > 1:
            # multiply first to save memory
            x = self.factor * x
            x = nnf.interpolate(x, align_corners=True, scale_factor=self.factor, mode=self.mode)

        # don't do anything if resize is 1
        return x

class ConvBlock(nn.Module):
    """
    Specific convolutional block followed by leakyrelu for unet.
    """

    def __init__(self, ndims, in_channels, out_channels,kernal_size=3, stride=1, padding=1, alpha=0.1):
        super().__init__()

        Conv = getattr(nn, 'Conv%dd' % ndims)
        self.main = Conv(in_channels, out_channels, kernal_size, stride, padding)
        self.activation = nn.LeakyReLU(alpha)

    def forward(self, x):
        out = self.main(x)
        out = self.activation(out)
        return out

class ConvInsBlock(nn.Module):
    """
    Specific convolutional block followed by leakyrelu for unet.
    """

    def __init__(self, in_channels, out_channels, kernal_size=3, stride=1, padding=1, alpha=0.1):
        super().__init__()

        self.main = nn.Conv3d(in_channels, out_channels, kernal_size, stride, padding)
        self.norm = nn.InstanceNorm3d(out_channels)
        # self.activation = nn.LeakyReLU(alpha)
        self.activation = nn.ReLU()

    def forward(self, x):
        out = self.main(x)
        out = self.norm(out)
        out = self.activation(out)
        return out

class UpConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=4, stride=2, alpha=0.1):
        super(UpConvBlock, self).__init__()

        self.upconv = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=1)

        self.actout = nn.Sequential(
            nn.InstanceNorm3d(out_channels),
            nn.LeakyReLU(alpha)
        )
    def forward(self, x):
        x = self.upconv(x)
        return self.actout(x)

class ResBlock(nn.Module):
    """
    VoxRes module
    """

    def __init__(self, channel, alpha=0.1):
        super(ResBlock, self).__init__()
        self.block = nn.Sequential(
            nn.InstanceNorm3d(channel),
            nn.LeakyReLU(alpha),
            nn.Conv3d(channel, channel, kernel_size=3, padding=1)
        )
        self.actout = nn.Sequential(
            nn.InstanceNorm3d(channel),
            nn.LeakyReLU(alpha),
        )
    def forward(self, x):
        out = self.block(x) + x
        return self.actout(out)

class Encoder_oneshotDWT(nn.Module):
    """
    Main model
    """

    def __init__(self, in_channel=1, first_out_channel=8):
        super(Encoder_oneshotDWT, self).__init__()

        c = first_out_channel
        self.conv0 = nn.Sequential(nn.Conv3d(in_channel, c, kernel_size=3, stride=1, padding=1),
                                   ConvInsBlock(c, c, 3, 1),
                                   ConvInsBlock(c, c, 3, 1))

        self.conv1 = nn.Sequential(
            # nn.Conv3d(2*c, 2*c, kernel_size=3, stride=2, padding=1),#80
            ConvInsBlock(2*c, 2*c),
            ConvInsBlock(2*c, 2*c)
        )

        self.conv2 = nn.Sequential(
            nn.Conv3d(2*c, 4*c, kernel_size=3, stride=2, padding=1),#80
            ConvInsBlock(4*c, 4*c),
            ConvInsBlock(4*c, 4*c)
        )

        self.conv3 = nn.Sequential(
            nn.Conv3d(4*c, 8*c, kernel_size=3, stride=2, padding=1),#20
            ConvInsBlock(8*c, 8*c),
            ConvInsBlock(8*c, 8*c)
        )


        self.maxpool = nn.MaxPool3d(2)

    def forward(self, x, wavelet):
        out0 = self.conv0(x)  # 1

        y = torch.cat([self.maxpool(out0), wavelet], dim=1)

        out1 = self.conv1(y)  # 1/2
        out2 = self.conv2(out1)  # 1/4
        out3 = self.conv3(out2)  # 1/8

        return out0, out1, out2, out3

class Encoder(nn.Module):
    """
    Main model
    """

    def __init__(self, in_channel=1, first_out_channel=8):
        super(Encoder, self).__init__()

        c = first_out_channel
        self.conv0 = nn.Sequential(nn.Conv3d(in_channel, c, kernel_size=3, stride=1, padding=1),
                                   ConvInsBlock(c, c, 3, 1),
                                   ConvInsBlock(c, c, 3, 1))

        self.conv1 = nn.Sequential(
            nn.Conv3d(c, 2*c, kernel_size=3, stride=2, padding=1),#80
            ConvInsBlock(2*c, 2*c),
            ConvInsBlock(2*c, 2*c)
        )

        self.conv2 = nn.Sequential(
            nn.Conv3d(2*c, 4*c, kernel_size=3, stride=2, padding=1),#80
            ConvInsBlock(4*c, 4*c),
            ConvInsBlock(4*c, 4*c)
        )

        self.conv3 = nn.Sequential(
            nn.Conv3d(4*c, 8*c, kernel_size=3, stride=2, padding=1),#20
            ConvInsBlock(8*c, 8*c),
            ConvInsBlock(8*c, 8*c)
        )

    def forward(self, x):
        out0 = self.conv0(x)  # 1
        out1 = self.conv1(out0)  # 1/2
        out2 = self.conv2(out1)  # 1/4
        out3 = self.conv3(out2)  # 1/8

        return out0, out1, out2, out3

class CConv(nn.Module):
    def __init__(self, channel, out_c):
        super(CConv, self).__init__()

        c = channel
        self.nff = NFFBlock(c)
        self.conv = nn.Sequential(
            ConvInsBlock(c, out_c, 3, 1),
            ConvInsBlock(out_c, out_c, 3, 1)
        )

    def forward(self, float_fm, fixed_fm, d_fm):
        # concat_fm = torch.cat([float_fm, fixed_fm, d_fm], dim=1)
        concat_fm = self.nff(float_fm, fixed_fm, d_fm)
        x = self.conv(concat_fm)
        return x


class WRNet(nn.Module):
    def __init__(self, inshape=(160,192,160), flow_multiplier=1.,in_channel=1, channels=8, device='cuda:0'):
        super(WRNet, self).__init__()
        self.flow_multiplier = flow_multiplier
        self.channels = channels
        self.step = 7
        self.inshape = inshape

        c = self.channels
        # self.encoder = Encoder(in_channel=in_channel, first_out_channel=channels)
        self.encoder = Encoder_wavelet(in_channels=in_channel, dim=c, device=device)

        self.upsample_trilin = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)#nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)


        self.warp = nn.ModuleList()
        self.diff = nn.ModuleList()
        for i in range(4):
            self.warp.append(SpatialTransformer([s // 2**i for s in inshape]))
            self.diff.append(VecInt([s // 2**i for s in inshape]))
            
        # bottleNeck
        self.cconv_4 = nn.Sequential(
            ConvInsBlock(16 * c, 8 * c, 3, 1),
            ConvInsBlock(8 * c, 8 * c, 3, 1)
        )

        # warp scale 2
        self.defconv4 = nn.Conv3d(8*c, 3, 3, 1, 1)
        self.defconv41 = nn.Conv3d(8*c, 3, 3, 1, 1)
        # self.defconv4.weight = nn.Parameter(Normal(0, 1e-5).sample(self.defconv4.weight.shape))
        # self.defconv4.bias = nn.Parameter(torch.zeros(self.defconv4.bias.shape)

        self.dconv4 = nn.Sequential(
            ConvInsBlock(3*8*c, 8*c),
            ConvInsBlock(8*c, 8*c)
        )
        
        self.upconv3 = UpConvBlock(8*c, 4*c, 4, 2)
        self.cconv_3 = CConv(3*4*c, 4*c)
        self.cconv_31 = CConv(3*4*c, 4*c)

        # warp scale 1
        self.defconv3 = nn.Conv3d(4*c, 3, 3, 1, 1)
        self.defconv31 = nn.Conv3d(4*c, 3, 3, 1, 1)
        # self.defconv3.weight = nn.Parameter(Normal(0, 1e-5).sample(self.defconv3.weight.shape))
        # self.defconv3.bias = nn.Parameter(torch.zeros(self.defconv3.bias.shape))
        self.dconv3 = ConvInsBlock(3 * 4 * c, 4 * c)
        
        self.upconv2 = UpConvBlock(4*c, 2*c, 4, 2)
        self.cconv_2 = CConv(3*2*c, 2*c)
        self.cconv_21 = CConv(3*2*c, 2*c)

        # warp scale 0
        self.defconv2 = nn.Conv3d(2*c, 3, 3, 1, 1)
        self.defconv21 = nn.Conv3d(2*c, 3, 3, 1, 1)
        # self.defconv2.weight = nn.Parameter(Normal(0, 1e-5).sample(self.defconv2.weight.shape))
        # self.defconv2.bias = nn.Parameter(torch.zeros(self.defconv2.bias.shape))
        self.dconv2 = ConvInsBlock(3 * 2 * c, 2 * c)

        self.dconv1 = ConvInsBlock(3 * c, c)
        self.upconv1 = UpConvBlock(2*c, c, 4, 2)
        self.cconv_1 = CConv(3*c, c)
        self.cconv_11 = CConv(3*c, c)

        # decoder layers
        self.defconv1 = nn.Conv3d(c, 3, 3, 1, 1)
        self.defconv11 = nn.Conv3d(c, 3, 3, 1, 1)


    def split_ch(self, a, n):
        c = a.shape[1]
        num = c // n
        # return  [a[:,3*i:(3*i+3),...] for i in range(n)]
        return  [a[:,num*i:(num*i+num),...] for i in range(n)]

    def forward(self, moving, fixed):

        # encode stage
        M1, M2, M3, M4 = self.encoder(moving)
        F1, F2, F3, F4 = self.encoder(fixed)
        # c=8, 2c, 4c, 8c  # 144, 72, 36, 18

        # first dec layer boottom
        C4 = torch.cat([F4, M4], dim=1)
        C4 = self.cconv_4(C4)  # (1,128,20,24,20)
        flow = self.defconv4(C4)  # (1,3,20,24,20)
        flow = self.diff[3](flow)
        warped = self.warp[3](M4, flow)
        C4 = self.dconv4(torch.cat([F4, warped, C4], dim=1))
        v = self.defconv41(C4)  # (1,3,20,24,20)
        w = self.diff[3](v)

        D3 = self.upconv3(C4)   # (1, 64, 40, 48, 40)
        flow = self.upsample_trilin(2*(self.warp[3](flow, w)+w))
        warped = self.warp[2](M3, flow)  # (1, 64, 40, 48, 40)
        C3 = self.cconv_3(F3, warped, D3)  #  3*4c-->4c
        v = self.defconv3(C3)
        w = self.diff[2](v)
        flow = self.warp[2](flow, w)+w
        warped = self.warp[2](M3, flow)  # (1, 64, 40, 48, 40)
        C3 = self.cconv_31(F3, warped, C3)  #  3*4c-->4c
        v = self.defconv31(C3)
        w = self.diff[2](v)

        D2 = self.upconv2(C3)
        flow = self.upsample_trilin(2*(self.warp[2](flow, w)+w))
        warped = self.warp[1](M2, flow)
        C2 = self.cconv_2(F2, warped, D2)  #  3*2c-->2c
        v = self.defconv2(C2)  # (1,3,80,96,80)
        w = self.diff[1](v)
        flow = self.warp[1](flow, w)+w
        warped = self.warp[1](M2, flow)
        # D2 = self.dconv2(C2)
        C2 = self.cconv_21(F2, warped, C2)
        v = self.defconv21(C2)  # (1,3,80,96,80)
        w = self.diff[1](v)

        D1 = self.upconv1(C2)  # (1,16,160,196,160)
        flow = self.upsample_trilin(2*(self.warp[1](flow, w)+w))  # （1,3,160,196,160)
        warped = self.warp[0](M1, flow)  # （1,16,160,196,160)
        C1 = self.cconv_1(F1, warped, D1)  # 3c-->c
        v = self.defconv1(C1)
        w = self.diff[0](v)
        flow = self.warp[0](flow, w)+w  # （1,3,160,196,160)

        warped = self.warp[0](M1, flow)
        # D1 = self.dconv1(C1)
        C1 = self.cconv_11(F1, warped, C1)
        v = self.defconv11(C1)  # (1,3,80,96,80)
        w = self.diff[0](v)
        flow = self.warp[0](flow, w)+w 

        # y_moved = self.warp[0](moving, flow)

        # return y_moved, flow
        return flow
    


if __name__ == '__main__':
    size = (1, 1, 144, 176, 144)
    net = WRNet(inshape=size[2:]).cuda()
    x = torch.rand(1, 1, 144, 176, 144).cuda()
    y = torch.rand(1, 1, 144, 176, 144).cuda()
    net.eval()  # 设置为评估模式，影响BatchNorm和Dropout
 
    s_time = time.time()
    out = net(x,y)
    e_time = time.time()
    print("infer_time: ", e_time - s_time)



    total = sum(v.numel() for v in net.state_dict().values())
    print(f"Total: {total / 1e6:.2f} M")

    
    # ========== 1. 参数量 ==========
    total_params = sum(p.numel() for p in net.parameters())
    trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)

    # 检查是否有共享参数
    print(f"\nUnique parameters: {len(set(id(p) for p in net.parameters()))}")
    
    print(f"Total parameters: {total_params / 1e6:.2f} M")
    print(f"Trainable parameters: {trainable_params / 1e6:.2f} M")
    
    # ========== 2. GFLOPs ==========
    # 方法1：使用thop库（推荐）
    try:
        flops, params = profile(net, inputs=(x, y), verbose=False)
        flops_g, params_m = clever_format([flops, params], "%.3f")
        print(f"FLOPs: {flops_g} ({flops / 1e9:.2f} G)")
        print(f"Params (from thop): {params_m}")
    except:
        print("thop not installed. Install with: pip install thop")
    

    
    # ========== 4. 额外：内存占用 ==========
    # 计算模型参数的内存占用（以MB为单位）
    param_memory = total_params * 4 / (1024 ** 2)  # 假设float32，每个参数4字节
    print(f"\nModel memory (parameters): {param_memory:.2f} MB")
    
    # 计算前向传播时的峰值内存（需要额外工具，如torch.cuda.memory_allocated）
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        out = net(x, y)
    peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 2)
    print(f"Peak GPU memory during inference: {peak_memory:.2f} MB")
    
    # 输出结果形状
    print(f"\nOutput shape: {out.shape}")

    # GPU预热

    with torch.no_grad():
        for _ in range(3):
            _ = net(x, y)
    
    # 同步GPU
    torch.cuda.synchronize()
    
    # 正式测试
    print(f"Measuring inference time ({10} iterations)...")
    times = []
    
    with torch.no_grad():
        for _ in range(10):
            torch.cuda.synchronize()  # 确保之前的操作完成
            start_time = time.time()
            
            out = net(x, y)
            
            torch.cuda.synchronize()  # 等待GPU完成
            end_time = time.time()
            
            times.append((end_time - start_time) * 1000)  # 转换为毫秒
    
    # 统计
    times = np.array(times)
    
    print("\n" + "="*50)
    print("Inference Time Statistics (ms):")
    print("="*50)
    print(f"Mean:     {np.mean(times):.2f} ms")
    print(f"Std:      {np.std(times):.2f} ms")
    print(f"Min:      {np.min(times):.2f} ms")
    print(f"Max:      {np.max(times):.2f} ms")
    print(f"Median:   {np.median(times):.2f} ms")
    print(f"95th percentile: {np.percentile(times, 95):.2f} ms")