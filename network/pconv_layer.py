
# network/pconv_layer.py
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn

class PartialConv2d(nn.Module):
    def __init__(self, in_channels, out_channels,
                 kernel_size, stride=1, padding=0,
                 dilation=1, bias=True, multi_channel=False):  
        super().__init__()
        self.input_conv = nn.Conv2d(in_channels, out_channels,
                                    kernel_size, stride, padding, dilation, bias=bias)
        # mask conv (conta quanti pixel validi sotto al kernel)
        self.mask_conv = nn.Conv2d(1, 1, kernel_size, stride, padding, dilation, bias=False)
        nn.init.constant_(self.mask_conv.weight, 1.0)
        self.mask_conv.requires_grad_(False)

        # area della finestra (per il fattore di rinormalizzazione)
        if isinstance(kernel_size, tuple):
            kh, kw = kernel_size
        else:
            kh = kw = kernel_size
        self.kernel_area = kh * kw

    def forward(self, x, mask):
        
        with torch.no_grad():
            mask_out = self.mask_conv(mask)                    
        x_masked = x * mask                                   

        raw_out = self.input_conv(x_masked)                

        eps = 1e-8
        mask_sum = mask_out.clamp(min=0.0)
       
        mask_ratio = (self.kernel_area / (mask_sum + eps)) * (mask_sum > 0).float()
        out = raw_out * mask_ratio                             

        # azzera dove nessun pixel valido ha contribuito
        out = out * (mask_out > 0).float()

        new_mask = (mask_out > 0).float()                 
        return out, new_mask