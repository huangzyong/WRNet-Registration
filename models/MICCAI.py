

import torch
import torch.nn as nn
import torch.nn.functional as F
from pdb import set_trace as stx
import numbers
import torch.nn.functional as nnf
from .InceptionNeXt import InceptionDWConv3d
from torch.distributions.normal import Normal
from .SDM import SDM
from .WiNet import *
from einops import rearrange

def initialize_weights_normal(*models):
    for model in models:
        for module in model.modules():
            if isinstance(module, nn.Conv3d) or isinstance(module, nn.Linear):
                if module.weight is not None:
                    nn.init.normal_(module.weight, mean=0.0, std=0.02)  # 均值为0.0，标准差为0.02
                if module.bias is not None:
                    module.bias.data.zero_()
            elif isinstance(module, nn.BatchNorm3d) or isinstance(module, nn.InstanceNorm3d):
                if module.weight is not None:
                    nn.init.normal_(module.weight, mean=1.0, std=0.02)  # 均值为1.0，标准差为0.02
                if module.bias is not None:
                    module.bias.data.zero_()

def initialize_weights_xavier(*models):
    for model in models:
        for module in model.modules():
            if isinstance(module, nn.Conv3d) or isinstance(module, nn.Linear):
                if module.weight is not None:
                    nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    module.bias.data.zero_()
            elif isinstance(module, nn.BatchNorm3d) or isinstance(module, nn.InstanceNorm3d):
                if module.weight is not None:
                    nn.init.constant_(module.weight, 1)
                if module.bias is not None:
                    module.bias.data.zero_()

def initialize_weights_kaiming(*models):
    for model in models:
        for module in model.modules():
            if isinstance(module, nn.Conv3d) or isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity='relu')  # 或者其他非线性激活函数
                if module.bias is not None:
                    module.bias.data.zero_()
            elif isinstance(module, nn.BatchNorm3d) or isinstance(module, nn.InstanceNorm3d):
                if module.weight is not None:
                    module.weight.data.fill_(1)
                if module.bias is not None:
                    module.bias.data.zero_()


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

    def __init__(self, size, nsteps=8):
        super().__init__()

        assert nsteps >= 0, 'nsteps should be >= 0, found: %d' % nsteps
        self.nsteps = nsteps
        self.scale = 1.0 / (2 ** self.nsteps)
        self.transformer = SpatialTransformer(size)

    def forward(self, vec):
        vec = vec * self.scale
        for _ in range(self.nsteps):
            vec = vec + self.transformer(vec, vec)
        return vec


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

##########################################################################
## Layer Norm

def to_3d(x):
    return rearrange(x, 'b c h w d -> b (h w d) c')

def to_4d(x,h,w, d):
    return rearrange(x, 'b (h w d) c -> b c h w d',h=h, w=w, d=d)

class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma+1e-5) * self.weight

class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma+1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type =='BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w, d = x.shape[-3:]
        return to_4d(self.body(to_3d(x)), h, w, d)



##########################################################################
## Gated-Dconv Feed-Forward Network (GDFN)
class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()

        hidden_features = int(dim*ffn_expansion_factor)

        self.project_in = nn.Conv3d(dim, hidden_features*2, kernel_size=1, bias=bias)

        self.dwconv = nn.Conv3d(hidden_features*2, hidden_features*2, kernel_size=3, stride=1, padding=1, groups=hidden_features*2, bias=bias)

        self.project_out = nn.Conv3d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x



##########################################################################
## Multi-DConv Head Transposed Self-Attention (MDTA)
class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv3d(dim, dim*3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv3d(dim*3, dim*3, kernel_size=3, stride=1, padding=1, groups=dim*3, bias=bias)
        self.project_out = nn.Conv3d(dim, dim, kernel_size=1, bias=bias)
        


    def forward(self, x):
        b,c,h,w, d = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q,k,v = qkv.chunk(3, dim=1)   
        # print("q1 shape; ", q.shape)
        
        q = rearrange(q, 'b (head c) h w d -> b head c (h w d)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w d -> b head c (h w d)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w d -> b head c (h w d)', head=self.num_heads)
        # print("q2 shape; ", q.shape)
        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)


        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v)
        
        out = rearrange(out, 'b head c (h w d) -> b (head c) h w d', head=self.num_heads, h=h, w=w, d=d)

        out = self.project_out(out)
        return out



##########################################################################
class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super(TransformerBlock, self).__init__()

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        # print("x; ", x.shape)
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))

        return x



##########################################################################
## Overlapped image patch embedding with 3x3 Conv
class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super(OverlapPatchEmbed, self).__init__()

        self.proj = nn.Conv3d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x):
        x = self.proj(x)

        return x



##########################################################################
## Resizing modules
class Downsample(nn.Module):
    def __init__(self, n_feat):
        super(Downsample, self).__init__()

        self.body = nn.Sequential(nn.Conv3d(n_feat, n_feat*2, kernel_size=3, stride=1, padding=1, bias=False),
                                #   nn.PixelUnshuffle(2)
                                  nn.MaxPool3d(2)
                                  )

    def forward(self, x):
        return self.body(x)

class Upsample(nn.Module):
    def __init__(self, n_feat):
        super(Upsample, self).__init__()

        self.body = nn.Sequential(nn.Conv3d(n_feat, n_feat//2, kernel_size=3, stride=1, padding=1, bias=False),
                                #   nn.PixelShuffle(2)
                                nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)
                                  )

    def forward(self, x):
        return self.body(x)

##########################################################################
##---------- Restormer -----------------------

class IDM(nn.Module):
    def __init__(self, in_c):
        super(IDM, self).__init__()
        
        self.conv = nn.Sequential(
            nn.Conv3d(in_c, 2 * in_c, 3, 1, 1),
            nn.InstanceNorm3d(2*in_c),
            nn.Conv3d(2 * in_c, 2 * in_c, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv3d(2 * in_c, 4 * in_c, 3, 1, 1),
            nn.InstanceNorm3d(2*in_c),
            nn.Conv3d(4 * in_c, 4 * in_c, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv3d(4 * in_c, 4 * in_c, 3, 1, 1),
            nn.Conv3d(4 * in_c, 4 * in_c, 3, 1, 1),
            nn.ReLU(inplace=True))
        # self.conv = ResDe(in_c=in_c, out_c=4*in_c)
        
        self.conv1 = nn.Sequential(
            nn.Conv3d(4 * in_c, 2 * in_c, 3, 1, 1),
            nn.Conv3d(2 * in_c, in_c, 1, 1, 0),
            nn.ReLU())
        
        self.conv2 = nn.Sequential(
            nn.Conv3d(4 * in_c, 2 * in_c, 3, 1, 1),
            nn.Conv3d(2 * in_c, 3, 1, 1, 0),
            nn.ReLU())
        
    def forward(self, x):
        s = self.conv(x)
        M = self.conv1(s)
        flow = self.conv2(s)
        return flow, M

class ChannelAttention(nn.Module):
    def __init__(self, channel, reduction=4):
        super(ChannelAttention, self).__init__()

        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.max_pool = nn.AdaptiveMaxPool3d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _, _ = x.size()
        y_avg = self.avg_pool(x).view(b, c)  # (1, c)
        y_max = self.max_pool(x).view(b, c)  # (1, c)
        y_avg = self.fc(y_avg).view(b, c, 1, 1, 1)
        y_max = self.fc(y_max).view(b, c, 1, 1, 1)

        return self.sigmoid(y_avg+y_max)  # (1, c, 1, 1, 1)


class NFFBlock(nn.Module):
    def __init__(self, channel):
        super(NFFBlock, self).__init__()

        c = channel
        self.conv = nn.Sequential(
            ConvInsBlock(c, c, 3, 1),
            ConvInsBlock(c, c, 3, 1)
        )
        self.weight_conv = nn.Sequential(
            nn.Conv3d(c, 3, 3, 1, 1),
            nn.Softmax(dim=1)
        )
        self.channel_attention = ChannelAttention(c)

    def forward(self, float_fm, fixed_fm, decon_fm):
        concat_fm = torch.cat([float_fm, fixed_fm, decon_fm], dim=1)
        x = self.conv(concat_fm)
        weight_map = self.weight_conv(x)
        concat = torch.cat([
            float_fm * weight_map[:, 0, ...].unsqueeze(1),
            fixed_fm * weight_map[:, 1, ...].unsqueeze(1),
            decon_fm * weight_map[:, 2, ...].unsqueeze(1)
        ], dim=1) # (1, 3*c, h, w, t)
        channel_wise = self.channel_attention(concat)
        return concat*channel_wise

class PAM_Module(nn.Module):
    """ Position attention module"""
    #Ref from SAGAN
    def __init__(self, in_dim):
        super(PAM_Module, self).__init__()
        self.chanel_in = in_dim

        self.query_conv = nn.Conv3d(in_channels=in_dim, out_channels=in_dim//8, kernel_size=1)
        self.key_conv = nn.Conv3d(in_channels=in_dim, out_channels=in_dim//8, kernel_size=1)
        self.value_conv = nn.Conv3d(in_channels=in_dim, out_channels=in_dim, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))

        self.softmax = nn.Softmax(dim=-1)
        
    def forward(self, x):
        """
            inputs :
                x : input feature maps( B X C X H X W)
            returns :
                out : attention value + input feature
                attention: B X (HxW) X (HxW)
        """
        m_batchsize, C, height, width, depth = x.size()
        proj_query = self.query_conv(x).view(m_batchsize, -1, width*height*depth).permute(0, 2, 1)
        proj_key = self.key_conv(x).view(m_batchsize, -1, width*height*depth)
        energy = torch.bmm(proj_query, proj_key)
        attention = self.softmax(energy)
        proj_value = self.value_conv(x).view(m_batchsize, -1, width*height*depth)

        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(m_batchsize, C, height, width, depth)

        out = self.gamma*out + x
        return out

class CAM_Module(nn.Module):
    """ Channel attention module"""
    def __init__(self, in_dim):
        super(CAM_Module, self).__init__()
        self.chanel_in = in_dim
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax  = nn.Softmax(dim=-1)
        
    def forward(self,x):
        """
            inputs :
                x : input feature maps( B X C X H X W)
            returns :
                out : attention value + input feature
                attention: B X C X C
        """
        m_batchsize, C, height, width, depth = x.size()
        proj_query = x.view(m_batchsize, C, -1)
        proj_key = x.view(m_batchsize, C, -1).permute(0, 2, 1)
        energy = torch.bmm(proj_query, proj_key)
        energy_new = torch.max(energy, -1, keepdim=True)[0].expand_as(energy)-energy
        attention = self.softmax(energy_new)
        proj_value = x.view(m_batchsize, C, -1)

        out = torch.bmm(attention, proj_value)
        out = out.view(m_batchsize, C, height, width, depth)

        out = self.gamma*out + x
        return out

class DA_Block(nn.Module):
    """ Channel attention module"""
    def __init__(self, in_dim):
        super(DA_Block, self).__init__()
        self.chanel_in = in_dim
        self.pam = PAM_Module(in_dim)
        self.cam = CAM_Module(in_dim)

    def forward(self,x):
        x1 = self.pam(x)
        x2 = self.cam(x)
        return x1+x2


# class CDWT_Block(nn.Module):
#     def __init__(self, dim, size, device='cuda:0'):
#         super(CDWT_Block, self).__init__()
#         c = dim
#         self.conv = nn.Sequential(ConvInsBlock(c, c),
#                                   ConvInsBlock(c, c))

#         self.dwt = DWT_3D(wavename='haar', device=device)
#         self.layernorm = nn.LayerNorm(size)
#         self.layernorm_1 = nn.LayerNorm(size)
#         self.dwc = nn.Sequential(InceptionDWConv3d(8 * c),
#                                  InceptionDWConv3d(8 * c))
        
#         self.cam = ChannelAttention(channel=8 * c)
#         self.idwt = IDWT_3D(wavename='haar', device=device)
        
    
#     def split_ch(self, a, n):
#         c = a.shape[1]
#         num = c // n
#         return [a[:, num*i:(num*i+num), ...] for i in range(n)]
    
#     def forward(self, x):
#         x_cnn = self.conv(x)
#         x_dwt = self.dwt(x)

        
#         x_dwt = self.layernorm(torch.cat(x_dwt, dim=1))
#         x_dwt = self.dwc(x_dwt)
        
#         # 计算注意力权重
#         attn = self.cam(x_dwt)
        
#         # CAM 加权
#         x_dwt = x_dwt * attn
        

#         LLL_8, LLH_8, LHL_8, LHH_8, HLL_8, HLH_8, HHL_8, HHH_8 = self.split_ch(x_dwt, 8)
#         x_dwt = self.idwt(LLL_8, LLH_8, LHL_8, LHH_8, HLL_8, HLH_8, HHL_8, HHH_8)
        
#         return x + x_cnn + x_dwt

class CDWT_Block(nn.Module):
    def __init__(self, dim, size, device='cuda:0'):
        super(CDWT_Block, self).__init__()
        c = dim
        self.conv = nn.Sequential(ConvInsBlock(c, c),
                                  ConvInsBlock(c, c))

        self.dwt= DWT_3D(wavename='haar', device=device)
        self.layernorm = nn.LayerNorm(size)
        self.layernorm_1 = nn.LayerNorm(size)
        self.dwc = nn.Sequential(InceptionDWConv3d(8 * c),
                                 InceptionDWConv3d(8 * c))
 
        self.cam = ChannelAttention(channel=8 * c)
        self.idwt = IDWT_3D(wavename='haar', device=device)
    def split_ch(self, a, n):
        c = a.shape[1]
        num = c // n
        # return  [a[:,3*i:(3*i+3),...] for i in range(n)]
        return  [a[:,num*i:(num*i+num),...] for i in range(n)]
    def forward(self, x):
        x_cnn = self.conv(x)
        x_dwt = self.dwt(x)
        
        x_dwt = self.layernorm(torch.cat(x_dwt, dim=1))
        x_dwt = self.dwc(x_dwt)

        x_dwt = x_dwt * self.cam(x_dwt)

        LLL_8, LLH_8, LHL_8, LHH_8, HLL_8, HLH_8, HHL_8, HHH_8 = self.split_ch(x_dwt, 8)
        x_dwt = self.idwt(LLL_8, LLH_8, LHL_8, LHH_8, HLL_8, HLH_8, HHL_8, HHH_8)

        return x + x_cnn + x_dwt

class Encoder_wavelet(nn.Module):
    def __init__(self, 
        in_channels=1, 
        dim = 8,  # 48
        device='cuda:0'
        ):

        super(Encoder_wavelet, self).__init__()

        c = dim
        self.conv0 = nn.Sequential(
            nn.Conv3d(in_channels, c, 3, 1, 1),
            CDWT_Block(c, size=(8*c, 72,88,72), device=device),
            )

        self.conv1 = nn.Sequential(
            nn.Conv3d(c, 2 * c, 3, 2, 1),
            CDWT_Block(2*c, size=(2*c*8,36,44,36), device=device),
            )

        self.conv2 = nn.Sequential(
            nn.Conv3d(2*c, 4*c, 3, 2, 1),
            CDWT_Block(4*c, size=(4*c*8, 18,22,18), device=device),
            )

        self.conv3 = nn.Sequential(
            nn.Conv3d(4*c, 8*c, 3, 2, 1),
            CDWT_Block(8*c, size=(8*c*8, 9,11,9), device=device),
            )


    def forward(self, x):
        out0 = self.conv0(x)  # 1

        out1 = self.conv1(out0)  # 1/2

        out2 = self.conv2(out1)  # 1/4

        out3 = self.conv3(out2)  # 1/8

        return out0, out1, out2, out3

class Encoder_wave(nn.Module):
    def __init__(self, 
        in_channels=1, 
        dim = 8,  # 48
        device='cuda:0',
        heads = [1,2,2,2],
        ffn_expansion_factor = 2.66,
        bias = False,
        LayerNorm_type = 'WithBias',   ## Other option 'BiasFree'
    ):

        super(Encoder_wave, self).__init__()

        c = dim
        self.conv0 = nn.Sequential(
            nn.Conv3d(in_channels, c, 3, 1, 1),
            ConvInsBlock(c, c),
            ConvInsBlock(c, c),
            # InceptionDWConv3d(c),
            # TransformerBlock(dim=dim, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)
        )

        self.conv1 = nn.Sequential(
            nn.Conv3d(c, 2 * c, 3, 1, 1),
            ConvInsBlock(2 * c, 2 * c),
            ConvInsBlock(2 * c, 2 * c),
            # InceptionDWConv3d(2*c),
            # TransformerBlock(dim=int(dim*2), num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)
        )

        self.conv2 = nn.Sequential(
            nn.Conv3d(2*c, 4*c, 3, 1, 1),
            ConvInsBlock(4 * c, 4 * c),
            ConvInsBlock(4 * c, 4 * c),
            # InceptionDWConv3d(4*c),
            # TransformerBlock(dim=int(dim*4), num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)
        )

        self.conv3 = nn.Sequential(
            nn.Conv3d(4*c, 8*c, 3, 1, 1),
            ConvInsBlock(8 * c, 8* c),
            ConvInsBlock(8 * c, 8 * c),
            # InceptionDWConv3d(8*c),
            # TransformerBlock(dim=int(dim*8), num_heads=heads[3], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type),
            # TransformerBlock(dim=int(dim*8), num_heads=heads[3], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)
        )

        self.wave= DWT_3D(wavename='haar', device=device)
        self.layernorm = nn.LayerNorm([8 * c * 8, 9, 11, 9])
        self.layernorm_1 = nn.LayerNorm([8 * c * 8, 9, 11, 9])
        self.dwc = nn.Sequential(InceptionDWConv3d(8 * c * 8),
                                 InceptionDWConv3d(8 * c * 8))
        # self.vit = nn.Sequential(TransformerBlock(dim=int(8 * c *8), num_heads=heads[3], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type),
        #                          TransformerBlock(dim=int(8 * c *8), num_heads=heads[3], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)
        #                         )
        self.vit = nn.Sequential(DA_Block(in_dim=int(8 * c *8)),
                                 DA_Block(in_dim=int(8 * c *8)))
        self.cam = ChannelAttention(channel=8 * c * 8)
        self.iDWT = IDWT_3D(wavename='haar', device=device)
        
        self.pool0 = nn.MaxPool3d(2)
        self.pool1 = nn.MaxPool3d(2)
        self.pool2 = nn.MaxPool3d(2)

    def split_ch(self, a, n):
        c = a.shape[1]
        num = c // n
        # return  [a[:,3*i:(3*i+3),...] for i in range(n)]
        return  [a[:,num*i:(num*i+num),...] for i in range(n)]
    def forward(self, x):

        out0 = self.conv0(x)  # 1
        out1 = self.conv1(self.pool0(out0))  # 1/2
        out2 = self.conv2(self.pool1(out1))  # 1/4
        out3 = self.conv3(self.pool2(out2))  # 1/8
        bottom = self.wave(out3)
        # print("botttom: ", bottom.shape)
        bottom_dwt = self.layernorm(torch.cat(bottom, dim=1))
        bottom_dwt = self.dwc(bottom_dwt)
        bottom_vit_cam = self.cam(self.vit(bottom_dwt))
        
        bottom_out = self.layernorm_1(bottom_vit_cam * bottom_dwt)
        
        LLL_8, LLH_8, LHL_8, LHH_8, HLL_8, HLH_8, HHL_8, HHH_8 = self.split_ch(bottom_out, 8)
        bottom_idwt = self.iDWT(LLL_8, LLH_8, LHL_8, LHH_8, HLL_8, HLH_8, HHL_8, HHH_8)
        # print("bottom_dwt: ", bottom_dwt.shape)
        # print("bottom_vit_cam: ", bottom_vit_cam.shape)
        # print("bottom_out: ", bottom_out.shape)
        # print("bottom_idwt: ", bottom_idwt.shape)
        # print('****')
        out3 = out3 + bottom_idwt

        return out0, out1, out2, out3

class Encoder(nn.Module):
    def __init__(self, 
        in_channels=1, 
        dim = 8,  # 48
        heads = [1,2,2,2],
        ffn_expansion_factor = 2.66,
        bias = False,
        LayerNorm_type = 'WithBias',   ## Other option 'BiasFree'
    ):

        super(Encoder, self).__init__()

        c = dim
        self.conv0 = nn.Sequential(
            nn.Conv3d(in_channels, c, 3, 1, 1),
            ConvInsBlock(c, c),
            ConvInsBlock(c, c),
            # InceptionDWConv3d(c),
            # TransformerBlock(dim=dim, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)
        )

        self.conv1 = nn.Sequential(
            nn.Conv3d(c, 2 * c, 3, 1, 1),
            ConvInsBlock(2 * c, 2 * c),
            ConvInsBlock(2 * c, 2 * c),
            # InceptionDWConv3d(2*c),
            # TransformerBlock(dim=int(dim*2), num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)
        )

        self.conv2 = nn.Sequential(
            nn.Conv3d(2*c, 4*c, 3, 1, 1),
            ConvInsBlock(4 * c, 4 * c),
            ConvInsBlock(4 * c, 4 * c),
            # InceptionDWConv3d(4*c),
            # TransformerBlock(dim=int(dim*4), num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)
        )

        self.conv3 = nn.Sequential(
            nn.Conv3d(4*c, 8*c, 3, 1, 1),
            ConvInsBlock(8 * c, 8* c),
            ConvInsBlock(8 * c, 8 * c),
            # InceptionDWConv3d(8*c),
            TransformerBlock(dim=int(dim*8), num_heads=heads[3], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type),
            TransformerBlock(dim=int(dim*8), num_heads=heads[3], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)
        )

        self.pool0 = nn.MaxPool3d(2)
        self.pool1 = nn.MaxPool3d(2)
        self.pool2 = nn.MaxPool3d(2)


    def forward(self, x):

        out0 = self.conv0(x)  # 1
        out1 = self.conv1(self.pool0(out0))  # 1/2
        out2 = self.conv2(self.pool1(out1))  # 1/4
        out3 = self.conv3(self.pool2(out2))  # 1/8

        return out0, out1, out2, out3
    
class Decoder(nn.Module):
    def __init__(self, size, in_channel, in_flow=True):
        super(Decoder, self).__init__()
        self.in_flow = in_flow
        self.stn = SpatialTransformer(size)
        if in_flow:
            
            self.upsample = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)
        
        self.sdm = SDM(in_channel, in_channel)
        self.conv1 = ConvInsBlock(3*in_channel, in_channel, 3, 1, 1)
        self.conv1_res = ConvInsBlock(3*in_channel, in_channel, 1, 1, 0)

        self.flow = nn.Conv3d(in_channel, 3, 3, 1, 1)
        self.flow.weight = nn.Parameter(Normal(0, 1e-5).sample(self.flow.weight.shape))
        self.flow.bias = nn.Parameter(torch.zeros(self.flow.bias.shape))
        
        self.nff = NFFBlock(3*in_channel)

        self.integrate = VecInt(size=size)

    def forward(self, x_moving, y_fixed, flow=None):

        x_sdm = self.sdm(x_moving, y_fixed)
        if self.in_flow:
            flow = self.upsample(flow*2)
            x_warped = self.stn(x_moving, flow)
            stack = self.nff(x_warped, x_sdm, y_fixed)
            stack = self.conv1(stack) + self.conv1_res(stack)
            flow = self.flow(stack)
            flow1 = self.integrate(flow)

            x_warped = self.stn(x_moving, flow1)
            stack = self.nff(x_warped, x_sdm, y_fixed)
            stack = self.conv1(stack) + self.conv1_res(stack)
            flow = self.flow(stack)

        else:
            # bottoms
            stack  = self.nff(x_moving, x_sdm, y_fixed)
            stack = self.conv1_res(stack) + self.conv1(stack)
            flow = self.flow(stack)
            flow1 = self.integrate(flow)

            x_warped = self.stn(x_moving, flow1)
            stack = self.nff(x_warped, x_sdm, y_fixed)
            stack = self.conv1(stack) + self.conv1_res(stack)
            flow = self.flow(stack)

        flow = self.stn(flow1, flow) + flow

        return flow


class Proposed_MIC(nn.Module):
    def __init__(self,
                 size=(144,176,144),
                 in_channel=1,
                 filters=8,
                 device='cuda:0'):
        super(Proposed_MIC, self).__init__()
        self.channels = filters
        self.size = size

        self.encoder = Encoder_wave(in_channels=in_channel, dim=filters, device=device)
        # self.encoder_f = Encoder_wave(in_channels=in_channel, dim=filters, device=device)
        
        self.upsample_trilin = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)

        self.transformer = nn.ModuleList()
        for i in range(3):
            self.transformer.append(SpatialTransformer([s // 2**i for s in size]))
        
        self.deblock4 = Decoder(size=[s // 8 for s in self.size], in_channel=8*filters, in_flow=False)
        self.deblock3 = Decoder(size=[s // 4 for s in self.size], in_channel=4*filters, in_flow=True)
        self.deblock2 = Decoder(size=[s // 2 for s in self.size], in_channel=2*filters, in_flow=True)
        self.deblock1 = Decoder(size=[s for s in self.size], in_channel=filters, in_flow=True)
        
        self.integrate4 = VecInt(size=[s // 8 for s in self.size])
        self.integrate3 = VecInt(size=[s // 4 for s in self.size])
        self.integrate2 = VecInt(size=[s // 2 for s in self.size])
        self.integrate1 = VecInt(size=size)

        self.apply(initialize_weights_normal)
        
    def forward(self, moving, fixed):

        # encode stage
        M1, M2, M3, M4 = self.encoder(moving)  # 8 16 32 64 128
        F1, F2, F3, F4 = self.encoder(fixed)
        
        flow4 = self.deblock4(M4, F4)  # 1 3 18 22 18
        flow4 = self.integrate4(flow4)
        
        flow3 = self.deblock3(M3, F3, flow4)  # 1 3 36 44 36
        flow3 = self.integrate3(flow3)
        flow3 = self.transformer[2](self.upsample_trilin(2*flow4), flow3)+flow3
        
        
        flow2 = self.deblock2(M2, F2, flow3)  # 1 3 72 88 72
        flow2 = self.integrate2(flow2)
        flow2 = self.transformer[1](self.upsample_trilin(2*flow3), flow2)+flow2
        
        
        flow = self.deblock1(M1, F1, flow2)  # 1 3 144 176 144
        flow = self.integrate1(flow)
        flow = self.transformer[0](self.upsample_trilin(2*flow2), flow)+flow

        # y_moved = self.transformer[0](moving, flow)

        # return y_moved, flow
        
        return flow




if __name__=="__main__":
    x = torch.rand(1,1,144,176,144).cuda(1)

    model = Proposed_MIC(size=(144,176,144)).cuda(1)
    out = model(x, x)
    print("out: shape: ", out.shape)