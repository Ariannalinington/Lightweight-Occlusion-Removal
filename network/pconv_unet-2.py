# network/pconv_unet.py
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F
from network.pconv_layer import PartialConv2d


class PConvUNet(nn.Module):
    def __init__(self):
        super(PConvUNet, self).__init__()

        # Encoder (PConv1–8)
        
        self.enc1 = PartialConv2d(3,   64, kernel_size=7, stride=2, padding=3, bias=True)   
        self.enc2 = PartialConv2d(64,  128, kernel_size=5, stride=2, padding=2, bias=True) 
        self.enc3 = PartialConv2d(128, 256, kernel_size=5, stride=2, padding=2, bias=True)  
        self.enc4 = PartialConv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=True) 
        self.enc5 = PartialConv2d(512, 512, kernel_size=3, stride=2, padding=1, bias=True)  
        self.enc6 = PartialConv2d(512, 512, kernel_size=3, stride=2, padding=1, bias=True) 
        self.enc7 = PartialConv2d(512, 512, kernel_size=3, stride=2, padding=1, bias=True)  
        self.enc8 = PartialConv2d(512, 512, kernel_size=3, stride=2, padding=1, bias=True)  

       
        # Decoder (PConv9–16)
       
        self.dec8 = PartialConv2d(512,   512, kernel_size=3, stride=1, padding=1, bias=True)  
        self.dec7 = PartialConv2d(1024,  512, kernel_size=3, stride=1, padding=1, bias=True)  
        self.dec6 = PartialConv2d(1024,  512, kernel_size=3, stride=1, padding=1, bias=True)  
        self.dec5 = PartialConv2d(1024,  512, kernel_size=3, stride=1, padding=1, bias=True)  
        self.dec4 = PartialConv2d(1024,  256, kernel_size=3, stride=1, padding=1, bias=True)  
        self.dec3 = PartialConv2d(512,   128, kernel_size=3, stride=1, padding=1, bias=True)
        self.dec2 = PartialConv2d(256,    64, kernel_size=3, stride=1, padding=1, bias=True) 
        self.dec1 = PartialConv2d(128,     3, kernel_size=3, stride=1, padding=1, bias=True) 

        # Attivazioni e BatchNorm 
        self.relu  = nn.ReLU(inplace=True)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

        self.bn64  = nn.BatchNorm2d(64)
        self.bn128 = nn.BatchNorm2d(128)
        self.bn256 = nn.BatchNorm2d(256)
        self.bn512 = nn.BatchNorm2d(512)

    def forward(self, img, mask):
        # Encoder 
        e1, m1 = self.enc1(img, mask);   e1 = self.relu(e1)
        e2, m2 = self.enc2(e1, m1);      e2 = self.bn128(self.relu(e2))
        e3, m3 = self.enc3(e2, m2);      e3 = self.bn256(self.relu(e3))
        e4, m4 = self.enc4(e3, m3);      e4 = self.bn512(self.relu(e4))
        e5, m5 = self.enc5(e4, m4);      e5 = self.bn512(self.relu(e5))
        e6, m6 = self.enc6(e5, m5);      e6 = self.bn512(self.relu(e6))
        e7, m7 = self.enc7(e6, m6);      e7 = self.bn512(self.relu(e7))
        e8, m8 = self.enc8(e7, m7);      e8 = self.bn512(self.relu(e8))

        # Decoder 
       
        d8, dm8 = self.dec8(F.interpolate(e8, scale_factor=2, mode='nearest'),
                            F.interpolate(m8, scale_factor=2, mode='nearest'))
        d8 = self.bn512(self.lrelu(d8))

        
        d7_in = torch.cat([d8, e7], dim=1)
        d7, dm7 = self.dec7(F.interpolate(d7_in, scale_factor=2, mode='nearest'),
                            F.interpolate(dm8,   scale_factor=2, mode='nearest'))
        d7 = self.bn512(self.lrelu(d7))

        d6_in = torch.cat([d7, e6], dim=1)
        d6, dm6 = self.dec6(F.interpolate(d6_in, scale_factor=2, mode='nearest'),
                            F.interpolate(dm7,   scale_factor=2, mode='nearest'))
        d6 = self.bn512(self.lrelu(d6))

        d5_in = torch.cat([d6, e5], dim=1)
        d5, dm5 = self.dec5(F.interpolate(d5_in, scale_factor=2, mode='nearest'),
                            F.interpolate(dm6,   scale_factor=2, mode='nearest'))
        d5 = self.bn512(self.lrelu(d5))

        d4_in = torch.cat([d5, e4], dim=1)
        d4, dm4 = self.dec4(F.interpolate(d4_in, scale_factor=2, mode='nearest'),
                            F.interpolate(dm5,   scale_factor=2, mode='nearest'))
        d4 = self.bn256(self.lrelu(d4))

        d3_in = torch.cat([d4, e3], dim=1)
        d3, dm3 = self.dec3(F.interpolate(d3_in, scale_factor=2, mode='nearest'),
                            F.interpolate(dm4,   scale_factor=2, mode='nearest'))
        d3 = self.bn128(self.lrelu(d3))

        d2_in = torch.cat([d3, e2], dim=1)
        d2, dm2 = self.dec2(F.interpolate(d2_in, scale_factor=2, mode='nearest'),
                            F.interpolate(dm3,   scale_factor=2, mode='nearest'))
        d2 = self.bn64(self.lrelu(d2))

        d1_in = torch.cat([d2, e1], dim=1)
        out, _ = self.dec1(F.interpolate(d1_in, scale_factor=2, mode='nearest'),
                           F.interpolate(dm2,   scale_factor=2, mode='nearest'))

        return torch.sigmoid(out)  # [0,1]