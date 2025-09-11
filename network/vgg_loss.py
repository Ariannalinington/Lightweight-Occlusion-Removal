# network/vgg_loss.py
# -*- coding: utf-8 -*-
"""
Perceptual and Style Loss based on VGG16 features.
Used in PEPSI++ training for more realistic inpainting.
"""
import torch
import torch.nn as nn
from torchvision import models

IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1)
IMNET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1)

def norm_imnet(x):
    
    return (x - IMNET_MEAN.to(x.device)) / IMNET_STD.to(x.device)

class VGG16FeatureExtractor(nn.Module):
  
    # Extract features from VGG16 at different layers, used for perceptual and style losses.
    
    def __init__(self, requires_grad=False):
        super().__init__()
        feats = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_FEATURES).features
        self.slice1 = nn.Sequential(*[feats[x] for x in range(4)])   # conv1_2
        self.slice2 = nn.Sequential(*[feats[x] for x in range(4, 9)])# conv2_2
        self.slice3 = nn.Sequential(*[feats[x] for x in range(9,16)])# conv3_3
        if not requires_grad:
            for p in self.parameters(): p.requires_grad = False

    def forward(self, x):
        h1 = self.slice1(x); h2 = self.slice2(h1); h3 = self.slice3(h2)
        return [h1,h2,h3]

class PerceptualStyleLoss(nn.Module):

    # Computes perceptual and style losses using VGG16 features.
    
    def __init__(self):
        super().__init__()
        self.vgg = VGG16FeatureExtractor()
        self.l1  = nn.L1Loss()

    def gram(self, f):
        b,c,h,w = f.shape
        F = f.view(b, c, h*w)
        return (F @ F.transpose(1,2)) / (c*h*w)

    def forward(self, output, comp, target):
        # clamp and normalize 
        output = norm_imnet(output.clamp(0,1))
        comp   = norm_imnet(comp.clamp(0,1))
        target = norm_imnet(target.clamp(0,1))

        fo = self.vgg(output); fc = self.vgg(comp); ft = self.vgg(target)

        perc = 0.0; style = 0.0
        for o,c,t in zip(fo,fc,ft):
            perc  += self.l1(o, t) + self.l1(c, t)        # come nel paper
            style += self.l1(self.gram(o), self.gram(t)) + \
                     self.l1(self.gram(c), self.gram(t))
        return perc, style

def total_variation_loss(img):
    return (img[:, :, :, :-1] - img[:, :, :, 1:]).abs().mean() + \
           (img[:, :, :-1, :] - img[:, :, 1:, :]).abs().mean()