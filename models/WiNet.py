import torch 
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from torch.nn import Module
import math, pywt
import numpy as np
from monai.networks.blocks import Convolution
from monai.networks.layers.factories import Norm, Act
from monai.networks.blocks import UpSample
from monai.utils import InterpolateMode, UpsampleMode
from monai.networks.layers.utils import get_act_layer
# wavelet='haar'
# wavelet='db4'

import time
from thop import profile, clever_format

def exists(x):
    return x is not None

def conv(in_c, out_c, k=3, s=1, p=1, dim=3, bias=True, 
         act='prelu', norm=None, drop=None):
    return Convolution(
            spatial_dims=dim,
            in_channels=in_c,
            out_channels=out_c,
            kernel_size=k,
            strides=s,
            padding=p,
            adn_ordering="NA" if exists(norm) else "A",
            act=act,
            dropout=drop,
            norm=norm,
            bias=bias,
        )

class conv_twice(nn.Module):
    def __init__(self, in_ch, out_ch, dim=3, s=1, act='prelu', norm=None):
        super(conv_twice, self).__init__()
        self.conv1 = conv( in_ch, out_ch, 3, s, 1, dim=dim, act=act, norm=norm)
        self.conv2 = conv(out_ch, out_ch, 3, 1, 1, dim=dim, act=act, norm=norm)
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        return x    

def up_sample(in_c, out_c, dim=3, train=True, act='prelu', s=2, align=True, mode='nearest'):
    if not train: act = None
    if mode =='nearest': align = None
#   mode = ['nearest', InterpolateMode.BILINEAR, InterpolateMode.TRILINEAR][dim-1]
    return nn.Sequential(UpSample(spatial_dims=dim, in_channels=in_c, out_channels=out_c,
                                scale_factor=s, kernel_size=2, size=None,
                                mode=UpsampleMode.DECONV if train else UpsampleMode.NONTRAINABLE,
                                pre_conv='default', 
                                interp_mode=mode, align_corners=align,
                                bias=True,
                                apply_pad_pool=True),
                                get_act_layer(act) if exists(act) else nn.Identity())

class Up_conv(nn.Module):
    def __init__(self, in_ch, out_ch, dim=3, 
                skip_c=0, act='prelu', norm=None, 
                train=True, mode='nearest', align=True):
        super(Up_conv, self).__init__()
        self.skip_c = skip_c
        self.up = up_sample(in_ch, in_ch, dim=dim, train=train, act=act, mode=mode, align=align)
        self.conv1 = conv(in_ch + skip_c, out_ch, 3, 1, 1, dim=dim, act=act, norm=norm)
        self.conv2 = conv(out_ch, out_ch, 3, 1, 1, dim=dim, act=act, norm=norm)
    
    def forward(self, x, skip_in=None):
        x = torch.cat((self.up(x), skip_in), 1) if self.skip_c>0 else self.up(x)
        x = self.conv1(x)
        x = self.conv2(x)
        return x

class DWTFunction_3D(Function):
    @staticmethod
    def forward(ctx, input,
                matrix_Low_0, matrix_Low_1, matrix_Low_2,
                matrix_High_0, matrix_High_1, matrix_High_2):
        ctx.save_for_backward(matrix_Low_0, matrix_Low_1, matrix_Low_2,
                              matrix_High_0, matrix_High_1, matrix_High_2)
        L = torch.matmul(matrix_Low_0, input)
        H = torch.matmul(matrix_High_0, input)
        LL = torch.matmul(L, matrix_Low_1).transpose(dim0 = 2, dim1 = 3)
        LH = torch.matmul(L, matrix_High_1).transpose(dim0 = 2, dim1 = 3)
        HL = torch.matmul(H, matrix_Low_1).transpose(dim0 = 2, dim1 = 3)
        HH = torch.matmul(H, matrix_High_1).transpose(dim0 = 2, dim1 = 3)
        # print("xx: ", matrix_Low_2.shape, LL.shape)
        LLL = torch.matmul(matrix_Low_2, LL).transpose(dim0 = 2, dim1 = 3)
        LLH = torch.matmul(matrix_Low_2, LH).transpose(dim0 = 2, dim1 = 3)
        LHL = torch.matmul(matrix_Low_2, HL).transpose(dim0 = 2, dim1 = 3)
        LHH = torch.matmul(matrix_Low_2, HH).transpose(dim0 = 2, dim1 = 3)
        HLL = torch.matmul(matrix_High_2, LL).transpose(dim0 = 2, dim1 = 3)
        HLH = torch.matmul(matrix_High_2, LH).transpose(dim0 = 2, dim1 = 3)
        HHL = torch.matmul(matrix_High_2, HL).transpose(dim0 = 2, dim1 = 3)
        HHH = torch.matmul(matrix_High_2, HH).transpose(dim0 = 2, dim1 = 3)
        return LLL, LLH, LHL, LHH, HLL, HLH, HHL, HHH

    @staticmethod
    def backward(ctx, grad_LLL, grad_LLH, grad_LHL, grad_LHH,
                      grad_HLL, grad_HLH, grad_HHL, grad_HHH):
        matrix_Low_0, matrix_Low_1, matrix_Low_2, matrix_High_0, matrix_High_1, matrix_High_2 = ctx.saved_variables
        grad_LL = torch.add(torch.matmul(matrix_Low_2.t(), grad_LLL.transpose(dim0 = 2, dim1 = 3)), torch.matmul(matrix_High_2.t(), grad_HLL.transpose(dim0 = 2, dim1 = 3))).transpose(dim0 = 2, dim1 = 3)
        grad_LH = torch.add(torch.matmul(matrix_Low_2.t(), grad_LLH.transpose(dim0 = 2, dim1 = 3)), torch.matmul(matrix_High_2.t(), grad_HLH.transpose(dim0 = 2, dim1 = 3))).transpose(dim0 = 2, dim1 = 3)
        grad_HL = torch.add(torch.matmul(matrix_Low_2.t(), grad_LHL.transpose(dim0 = 2, dim1 = 3)), torch.matmul(matrix_High_2.t(), grad_HHL.transpose(dim0 = 2, dim1 = 3))).transpose(dim0 = 2, dim1 = 3)
        grad_HH = torch.add(torch.matmul(matrix_Low_2.t(), grad_LHH.transpose(dim0 = 2, dim1 = 3)), torch.matmul(matrix_High_2.t(), grad_HHH.transpose(dim0 = 2, dim1 = 3))).transpose(dim0 = 2, dim1 = 3)
        grad_L = torch.add(torch.matmul(grad_LL, matrix_Low_1.t()), torch.matmul(grad_LH, matrix_High_1.t()))
        grad_H = torch.add(torch.matmul(grad_HL, matrix_Low_1.t()), torch.matmul(grad_HH, matrix_High_1.t()))
        grad_input = torch.add(torch.matmul(matrix_Low_0.t(), grad_L), torch.matmul(matrix_High_0.t(), grad_H))
        return grad_input, None, None, None, None, None, None, None, None


class IDWTFunction_3D(Function):
    @staticmethod
    def forward(ctx, input_LLL, input_LLH, input_LHL, input_LHH,
                     input_HLL, input_HLH, input_HHL, input_HHH,
                     matrix_Low_0, matrix_Low_1, matrix_Low_2,
                     matrix_High_0, matrix_High_1, matrix_High_2):
        ctx.save_for_backward(matrix_Low_0, matrix_Low_1, matrix_Low_2,
                              matrix_High_0, matrix_High_1, matrix_High_2)
       
        input_LL = torch.add(torch.matmul(matrix_Low_2.t(), input_LLL.transpose(dim0 = 2, dim1 = 3)), torch.matmul(matrix_High_2.t(), input_HLL.transpose(dim0 = 2, dim1 = 3))).transpose(dim0 = 2, dim1 = 3)
        input_LH = torch.add(torch.matmul(matrix_Low_2.t(), input_LLH.transpose(dim0 = 2, dim1 = 3)), torch.matmul(matrix_High_2.t(), input_HLH.transpose(dim0 = 2, dim1 = 3))).transpose(dim0 = 2, dim1 = 3)
        input_HL = torch.add(torch.matmul(matrix_Low_2.t(), input_LHL.transpose(dim0 = 2, dim1 = 3)), torch.matmul(matrix_High_2.t(), input_HHL.transpose(dim0 = 2, dim1 = 3))).transpose(dim0 = 2, dim1 = 3)
        input_HH = torch.add(torch.matmul(matrix_Low_2.t(), input_LHH.transpose(dim0 = 2, dim1 = 3)), torch.matmul(matrix_High_2.t(), input_HHH.transpose(dim0 = 2, dim1 = 3))).transpose(dim0 = 2, dim1 = 3)
        input_L = torch.add(torch.matmul(input_LL, matrix_Low_1.t()), torch.matmul(input_LH, matrix_High_1.t()))
        input_H = torch.add(torch.matmul(input_HL, matrix_Low_1.t()), torch.matmul(input_HH, matrix_High_1.t()))
        output = torch.add(torch.matmul(matrix_Low_0.t(), input_L), torch.matmul(matrix_High_0.t(), input_H))
        return output
    @staticmethod
    def backward(ctx, grad_output):
        matrix_Low_0, matrix_Low_1, matrix_Low_2, matrix_High_0, matrix_High_1, matrix_High_2 = ctx.saved_variables
        grad_L = torch.matmul(matrix_Low_0, grad_output)
        grad_H = torch.matmul(matrix_High_0, grad_output)
        grad_LL = torch.matmul(grad_L, matrix_Low_1).transpose(dim0 = 2, dim1 = 3)
        grad_LH = torch.matmul(grad_L, matrix_High_1).transpose(dim0 = 2, dim1 = 3)
        grad_HL = torch.matmul(grad_H, matrix_Low_1).transpose(dim0 = 2, dim1 = 3)
        grad_HH = torch.matmul(grad_H, matrix_High_1).transpose(dim0 = 2, dim1 = 3)
        grad_LLL = torch.matmul(matrix_Low_2, grad_LL).transpose(dim0 = 2, dim1 = 3)
        grad_LLH = torch.matmul(matrix_Low_2, grad_LH).transpose(dim0 = 2, dim1 = 3)
        grad_LHL = torch.matmul(matrix_Low_2, grad_HL).transpose(dim0 = 2, dim1 = 3)
        grad_LHH = torch.matmul(matrix_Low_2, grad_HH).transpose(dim0 = 2, dim1 = 3)
        grad_HLL = torch.matmul(matrix_High_2, grad_LL).transpose(dim0 = 2, dim1 = 3)
        grad_HLH = torch.matmul(matrix_High_2, grad_LH).transpose(dim0 = 2, dim1 = 3)
        grad_HHL = torch.matmul(matrix_High_2, grad_HL).transpose(dim0 = 2, dim1 = 3)
        grad_HHH = torch.matmul(matrix_High_2, grad_HH).transpose(dim0 = 2, dim1 = 3)
        return grad_LLL, grad_LLH, grad_LHL, grad_LHH, grad_HLL, grad_HLH, grad_HHL, grad_HHH, None, None, None, None, None, None

class DWT_3D(Module):
    """
    input: (N, C, D, H, W)
    output: -- LLL (N, C, D/2, H/2, W/2)
            -- LLH (N, C, D/2, H/2, W/2)
            -- LHL (N, C, D/2, H/2, W/2)
            -- LHH (N, C, D/2, H/2, W/2)
            -- HLL (N, C, D/2, H/2, W/2)
            -- HLH (N, C, D/2, H/2, W/2)
            -- HHL (N, C, D/2, H/2, W/2)
            -- HHH (N, C, D/2, H/2, W/2)
    """
    def __init__(self, wavename, device):
        """
        :param band_low: low-frequency filter of wavelet 
        :param band_high: high-frequency filter of wavelet 
        """
        super(DWT_3D, self).__init__()
        self.device = device
        wavelet = pywt.Wavelet(wavename)
        self.band_low = wavelet.rec_lo
        self.band_high = wavelet.rec_hi
        assert len(self.band_low) == len(self.band_high)
        self.band_length = len(self.band_low)
        assert self.band_length % 2 == 0
        self.band_length_half = math.floor(self.band_length / 2)
     
    def get_matrix(self):
        """
        generate matrix
        :return:
        """
        L1 = np.max((self.input_height, self.input_width))
        L = math.floor(L1 / 2)
        matrix_h = np.zeros( ( L,      L1 + self.band_length - 2 ),dtype=np.float32)
        matrix_g = np.zeros( ( L1 - L, L1 + self.band_length - 2 ),dtype=np.float32)
        end = None if self.band_length_half == 1 else (-self.band_length_half+1)

        index = 0
        for i in range(L):
            for j in range(self.band_length):
                matrix_h[i, index+j] = self.band_low[j]
            index += 2
        matrix_h_0 = matrix_h[0:(math.floor(self.input_height / 2)), 0:(self.input_height + self.band_length - 2)]
        matrix_h_1 = matrix_h[0:(math.floor(self.input_width / 2)),  0:(self.input_width + self.band_length - 2)]
        matrix_h_2 = matrix_h[0:(math.floor(self.input_depth / 2)),  0:(self.input_depth + self.band_length - 2)]

        index = 0
        for i in range(L1 - L):
            for j in range(self.band_length):
                matrix_g[i, index+j] = self.band_high[j]
            index += 2
        matrix_g_0 = matrix_g[0:(self.input_height - math.floor(self.input_height / 2)),0:(self.input_height + self.band_length - 2)]
        matrix_g_1 = matrix_g[0:(self.input_width - math.floor(self.input_width / 2)),0:(self.input_width + self.band_length - 2)]
        matrix_g_2 = matrix_g[0:(self.input_depth - math.floor(self.input_depth / 2)),0:(self.input_depth + self.band_length - 2)]

        matrix_h_0 = matrix_h_0[:,(self.band_length_half-1):end]
        matrix_h_1 = matrix_h_1[:,(self.band_length_half-1):end]
        matrix_h_1 = np.transpose(matrix_h_1)
        matrix_h_2 = matrix_h_2[:,(self.band_length_half-1):end]

        matrix_g_0 = matrix_g_0[:,(self.band_length_half-1):end]
        matrix_g_1 = matrix_g_1[:,(self.band_length_half-1):end]
        matrix_g_1 = np.transpose(matrix_g_1)
        matrix_g_2 = matrix_g_2[:,(self.band_length_half-1):end]
        
        if torch.cuda.is_available():
            self.matrix_low_0 = torch.tensor(matrix_h_0).to(self.device)
            self.matrix_low_1 = torch.tensor(matrix_h_1).to(self.device)
            self.matrix_low_2 = torch.tensor(matrix_h_2).to(self.device)
            self.matrix_high_0 = torch.tensor(matrix_g_0).to(self.device)
            self.matrix_high_1 = torch.tensor(matrix_g_1).to(self.device)
            self.matrix_high_2 = torch.tensor(matrix_g_2).to(self.device)
        else:
            self.matrix_low_0 = torch.tensor(matrix_h_0)
            self.matrix_low_1 = torch.tensor(matrix_h_1)
            self.matrix_low_2 = torch.tensor(matrix_h_2)
            self.matrix_high_0 = torch.tensor(matrix_g_0)
            self.matrix_high_1 = torch.tensor(matrix_g_1)
            self.matrix_high_2 = torch.tensor(matrix_g_2)

    def forward(self, input):
        assert len(input.size()) == 5
        self.input_depth  = input.size()[-3]
        self.input_height = input.size()[-2]
        self.input_width  = input.size()[-1]
        #assert self.input_height > self.band_length and self.input_width > self.band_length and self.input_depth > self.band_length
        self.get_matrix()
        return DWTFunction_3D.apply(input, self.matrix_low_0, self.matrix_low_1, self.matrix_low_2,
                                           self.matrix_high_0, self.matrix_high_1, self.matrix_high_2)


class IDWT_3D(Module):
    """
    input:  -- LLL (N, C, D/2, H/2, W/2)
            -- LLH (N, C, D/2, H/2, W/2)
            -- LHL (N, C, D/2, H/2, W/2)
            -- LHH (N, C, D/2, H/2, W/2)
            -- HLL (N, C, D/2, H/2, W/2)
            -- HLH (N, C, D/2, H/2, W/2)
            -- HHL (N, C, D/2, H/2, W/2)
            -- HHH (N, C, D/2, H/2, W/2)
    output: (N, C, D, H, W)
    """
    def __init__(self, wavename, device):
        """
        :param band_low:  low-frequency filter of wavelet 
        :param band_high: high-frequency filter of wavelet 
        """
        super(IDWT_3D, self).__init__()
        self.device = device
        wavelet = pywt.Wavelet(wavename)
        self.band_low = wavelet.dec_lo
        self.band_high = wavelet.dec_hi
        self.band_low.reverse()
        self.band_high.reverse()
        assert len(self.band_low) == len(self.band_high)
        self.band_length = len(self.band_low)
        assert self.band_length % 2 == 0
        self.band_length_half = math.floor(self.band_length / 2)

    def get_matrix(self):
        """
        generate matrix
        :return:
        """
        L1 = np.max((self.input_height, self.input_width))
        L = math.floor(L1 / 2)
        matrix_h = np.zeros( ( L,      L1 + self.band_length - 2 ), dtype='float32')
        matrix_g = np.zeros( ( L1 - L, L1 + self.band_length - 2 ), dtype='float32')
        end = None if self.band_length_half == 1 else (-self.band_length_half+1)

        index = 0
        for i in range(L):
            for j in range(self.band_length):
                matrix_h[i, index+j] = self.band_low[j]
            index += 2
        matrix_h_0 = matrix_h[0:(math.floor(self.input_height / 2)), 0:(self.input_height + self.band_length - 2)]
        matrix_h_1 = matrix_h[0:(math.floor(self.input_width  / 2)), 0:(self.input_width  + self.band_length - 2)]
        matrix_h_2 = matrix_h[0:(math.floor(self.input_depth  / 2)), 0:(self.input_depth  + self.band_length - 2)]

        index = 0
        for i in range(L1 - L):
            for j in range(self.band_length):
                matrix_g[i, index+j] = self.band_high[j]
            index += 2
        matrix_g_0 = matrix_g[0:(self.input_height - math.floor(self.input_height / 2)) ,0:(self.input_height + self.band_length - 2)]
        matrix_g_1 = matrix_g[0:(self.input_width  - math.floor(self.input_width  / 2)), 0:(self.input_width  + self.band_length - 2)]
        matrix_g_2 = matrix_g[0:(self.input_depth  - math.floor(self.input_depth  / 2)), 0:(self.input_depth  + self.band_length - 2)]

        matrix_h_0 = matrix_h_0[:,(self.band_length_half-1):end]
        matrix_h_1 = matrix_h_1[:,(self.band_length_half-1):end]
        matrix_h_1 = np.transpose(matrix_h_1)
        matrix_h_2 = matrix_h_2[:,(self.band_length_half-1):end]

        matrix_g_0 = matrix_g_0[:,(self.band_length_half-1):end]
        matrix_g_1 = matrix_g_1[:,(self.band_length_half-1):end]
        matrix_g_1 = np.transpose(matrix_g_1)
        matrix_g_2 = matrix_g_2[:,(self.band_length_half-1):end]
        if torch.cuda.is_available():
            self.matrix_low_0 = torch.tensor(matrix_h_0).to(self.device)
            self.matrix_low_1 = torch.tensor(matrix_h_1).to(self.device)
            self.matrix_low_2 = torch.tensor(matrix_h_2).to(self.device)
            self.matrix_high_0 = torch.tensor(matrix_g_0).to(self.device)
            self.matrix_high_1 = torch.tensor(matrix_g_1).to(self.device)
            self.matrix_high_2 = torch.tensor(matrix_g_2).to(self.device)
        else:
            self.matrix_low_0 = torch.tensor(matrix_h_0)
            self.matrix_low_1 = torch.tensor(matrix_h_1)
            self.matrix_low_2 = torch.tensor(matrix_h_2)
            self.matrix_high_0 = torch.tensor(matrix_g_0)
            self.matrix_high_1 = torch.tensor(matrix_g_1)
            self.matrix_high_2 = torch.tensor(matrix_g_2)

    def forward(self, LLL, LLH, LHL, LHH, HLL, HLH, HHL, HHH):
        assert len(LLL.size()) == len(LLH.size()) == len(LHL.size()) == len(LHH.size()) == 5
        assert len(HLL.size()) == len(HLH.size()) == len(HHL.size()) == len(HHH.size()) == 5
        self.input_depth  = LLL.size()[-3] + HHH.size()[-3]
        self.input_height = LLL.size()[-2] + HHH.size()[-2]
        self.input_width  = LLL.size()[-1] + HHH.size()[-1]
        #assert self.input_height > self.band_length and self.input_width > self.band_length and self.input_depth > self.band_length
        self.get_matrix()
        return IDWTFunction_3D.apply(LLL, LLH, LHL, LHH, HLL, HLH, HHL, HHH,
                                     self.matrix_low_0, self.matrix_low_1, self.matrix_low_2,
                                     self.matrix_high_0, self.matrix_high_1, self.matrix_high_2)
    
class WiNet(nn.Module):
    def __init__(self, in_channel, n_classes, start_channel, wavelet='haar', dwt_fn=1, up_train =True, device='cuda:0'):
        self.in_channel = in_channel
        self.n_classes = n_classes
        self.ch = start_channel
        act = "leakyrelu"
        # act = "prelu"
        # act =  ("leakyrelu", {"negative_slope": 0.2})  
     
        norm_enc  = None # batch | instance
        norm_dec  = None # batch | instance


        super(WiNet, self).__init__()

        self.DWT  =  DWT_3D(wavename=wavelet, device=device)
        self.iDWT = IDWT_3D(wavename=wavelet, device=device)
        
        self.layer1 =  conv_twice(8*self.in_channel, self.ch*4,  s=1,  act=act, norm='INSTANCE')
        
        self.layer2 =  conv_twice(self.ch*4, self.ch*4,  s=2,  act=act,norm=norm_enc) 
        self.layer3 =  conv_twice(self.ch*4, self.ch*8,  s=2,  act=act,norm=norm_enc)  
        self.layer4 =  conv_twice(self.ch*8, self.ch*8,  s=2,  act=act,norm=norm_enc)  
        
        self.up_conv1 = Up_conv(self.ch*8, self.ch*8, train=up_train, act=act, norm=norm_dec, skip_c=self.ch*8)
        self.f_1_8 = self.to_out(self.ch*8, 8*3)
        
        self.up_conv2 = Up_conv(self.ch*8, self.ch*8, train=up_train, act=act, norm=norm_dec, skip_c=self.ch*4)
        self.f_1_4 = self.to_out(self.ch*8, 7*3)
        
        self.up_conv3 = Up_conv(self.ch*8, self.ch*4, train=up_train, act=act, norm=norm_dec, skip_c=self.ch*4)
        self.f_1_2 = self.to_out(self.ch*4, 7*3)

        self.group_conv1 = nn.Sequential(nn.Conv3d(21*2,21*2,3,1,1, groups=7),
                                         get_act_layer(act),
                                         nn.Conv3d(21*2,21, 3,1,1,  groups=7),
                                         )
        self.group_conv2 = nn.Sequential(nn.Conv3d(21*2,21*2,3,1,1, groups=7),
                                         get_act_layer(act),
                                         nn.Conv3d(21*2,21, 3,1,1,  groups=7)
                                         )
        
        self.conv1 = nn.Conv3d(3, 3, 3, stride=1, padding=1, groups=3, bias=False)
        self.conv2 = nn.Conv3d(3, 3, 3, stride=1, padding=1, groups=3, bias=False)
        self.conv3 = nn.Conv3d(3, 3, 3, stride=1, padding=1, groups=3, bias=False)
       
    def to_out(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        layer = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False),
                )
        return layer

    def cat_h(self, LLH, LHL, LHH, HLL, HLH, HHL, HHH,  
                    LLH_,LHL_,LHH_,HLL_,HLH_,HHL_,HHH_, scale=2):
        LLH, LHL, LHH, HLL, HLH, HHL, HHH = self.split_ch(self.up(torch.cat([LLH, LHL, LHH, HLL, HLH, HHL, HHH],dim=1), scale), 7)
        return torch.cat([LLH, LLH_, 
                          LHL, LHL_, 
                          LHH, LHH_,
                          HLL, HLL_, 
                          HLH, HLH_, 
                          HHL, HHL_, 
                          HHH, HHH_], dim=1)
        
    
    def up(self, x, scale=2):
        return F.interpolate(x, scale_factor=scale, mode='trilinear', align_corners=True) 
    
    def split_ch(self, a, n):
        return  [a[:,3*i:(3*i+3),...] for i in range(n)]
    

    def forward(self, x, y, multi=False):
        e0 = torch.cat((*self.DWT(x), *self.DWT(y)), 1)
        
        e1 = self.layer1(e0) # 64 64 48   | [80, 96, 112]

        e2 = self.layer2(e1) # 32 32 24   | [40, 48, 56]
        e3 = self.layer3(e2) # 16 16 12   | [20, 24, 28]
        e4 = self.layer4(e3) # 8 8 6      | [10, 12, 14]
                             # 4 4 3      | [5, 6, 7]
       
        d0 = self.up_conv1(e4, e3)
        idwt_1_8 = self.f_1_8(d0)
        
        d1 = self.up_conv2(d0, e2)
        idwt_1_4 = self.f_1_4(d1)
       
        d2 = self.up_conv3(d1, e1) 
        idwt_1_2 = self.f_1_2(d2)
       
        LLL_8, LLH_8, LHL_8, LHH_8, HLL_8, HLH_8, HHL_8, HHH_8 = self.split_ch(idwt_1_8, 8)
        LLH_4, LHL_4, LHH_4, HLL_4, HLH_4, HHL_4, HHH_4        = self.split_ch(idwt_1_4, 7)
        LLH_2, LHL_2, LHH_2, HLL_2, HLH_2, HHL_2, HHH_2        = self.split_ch(idwt_1_2, 7)
        
        xy_LLL_1_4 = self.conv1(self.iDWT(LLL_8, LLH_8, LHL_8, LHH_8, HLL_8, HLH_8, HHL_8, HHH_8))
     
        cat_value = self.cat_h(LLH_8,LHL_8,LHH_8,HLL_8,HLH_8,HHL_8,HHH_8,
                               LLH_4,LHL_4,LHH_4,HLL_4,HLH_4,HHL_4,HHH_4, scale=2)
    
        group_cov = self.group_conv1(cat_value)   
        LLH_4_, LHL_4_, LHH_4_, HLL_4_, HLH_4_, HHL_4_, HHH_4_ = self.split_ch(group_cov, 7)
    
        xy_LLL_1_2 = self.conv2(self.iDWT(xy_LLL_1_4, LLH_4_, LHL_4_, LHH_4_, HLL_4_, HLH_4_, HHL_4_, HHH_4_))
  
        cat_value2 = self.cat_h(LLH_4, LHL_4, LHH_4, HLL_4, HLH_4, HHL_4, HHH_4, 
                                LLH_2,LHL_2,LHH_2,HLL_2,HLH_2,HHL_2,HHH_2, scale=2)
        
        group_cov2 = self.group_conv2(cat_value2)   
        LLH_2_, LHL_2_, LHH_2_, HLL_2_, HLH_2_, HHL_2_, HHH_2_ = self.split_ch(group_cov2, 7)
         
        xy_LLL_1_1 = self.conv3(self.iDWT(xy_LLL_1_2, LLH_2_, LHL_2_, LHH_2_, HLL_2_, HLH_2_, HHL_2_, HHH_2_ ))
        f_xy = xy_LLL_1_1
        

        return f_xy




if __name__ == '__main__':
    # 输入数据
    x = torch.rand(1, 1, 144, 176, 144).cuda()
    y = torch.rand(1, 1, 144, 176, 144).cuda()
    
    # 初始化模型
    net = WiNet(2, 3, 8, wavelet='haar').cuda()
    net.eval()  # 设置为评估模式，影响BatchNorm和Dropout
    run_times = []
    for i in range(5):
        s_time = time.time()
        out = net(x,y)
        e_time = time.time()
        run_times.append(e_time-s_time)
    print("infer_time: ", np.mean(run_times))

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