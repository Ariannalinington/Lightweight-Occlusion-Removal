# network/pepsi_model.py
# -*- coding: utf-8 -*-
"""
PEPSINet: Fast and Lightweight Network for Image Inpainting (PEPSI++).
Implementa:
- Encoder
- Coarse Decoder
- CAMLight (Contextual Attention Module, versione modificata)
- Inpainting Decoder
- Rete finale PEPSINet (coarse + refined)
"""


import torch
import torch.nn as nn
import torch.nn.functional as F

"""Encoder
riceve in input shape B,4,256,256 (immagine rgb +mask), produce output B,256,32,32
"""

class Encoder(nn.Module):
    def __init__(self, in_channels=4):
        super(Encoder, self).__init__()

        def conv_block(in_c, out_c, k=3, s=1, d=1):
            pad = ((k - 1) * d) // 2
            return nn.Sequential(
                nn.ReflectionPad2d(pad),
                nn.Conv2d(in_c, out_c, kernel_size=k, stride=s, dilation=d, padding=0),
                nn.ELU(inplace=True)
            )

        self.model = nn.Sequential(

            conv_block(in_channels, 32, k=5, s=1),

            conv_block(32, 64, k=3, s=2),

            conv_block(64, 64, k=3, s=1),

            conv_block(64, 128, k=3, s=2),

            conv_block(128, 128, k=3, s=1),

            conv_block(128, 256, k=3, s=2),

            conv_block(256, 256, k=3, s=1, d=2),
            conv_block(256, 256, k=3, s=1, d=4),
            conv_block(256, 256, k=3, s=1, d=8),
            conv_block(256, 256, k=3, s=1, d=1),
        )

    def forward(self, x):
        return self.model(x)

"""Coarse Decoder"""

class CoarseDecoder(nn.Module):
    def __init__(self):
        super(CoarseDecoder, self).__init__()

        def conv_block(in_c, out_c):
            return nn.Sequential(
                nn.ReflectionPad2d(1),
                nn.Conv2d(in_c, out_c, kernel_size=3, stride=1, padding=0),
                nn.ELU(inplace=True)
            )

        self.decoder = nn.Sequential(

            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.ELU(inplace=True),
            conv_block(128, 128),


            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ELU(inplace=True),
            conv_block(64, 64),


            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ELU(inplace=True),
            conv_block(32, 3)
        )

    def forward(self, x):
        return self.decoder(x)

"""CAM (Contextual Attention Module)

"""


class CAMLightModified(nn.Module):

    def __init__(self, channels: int, k: int = 3, tau: float = 0.5):
        super().__init__()
        assert k in (3, 5, 7)
        self.k = k
        self.tau = tau

        red = max(8, channels // 2)
        self.to_q = nn.Conv2d(channels, red, kernel_size=1, bias=False)
        self.to_k = nn.Conv2d(channels, red, kernel_size=1, bias=False)
        self.to_v = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

    def forward(self, feats: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        
        B, C, H, W = feats.shape
        k = self.k
        pad = k // 2
        K2 = k * k
        center_idx = (K2 // 2) 

        # Proiezioni
        q = self.to_q(feats)        
        kf = self.to_k(feats)         
        v = self.to_v(feats)         

        
        q_u = F.unfold(q,  kernel_size=k, padding=pad)  
        k_u = F.unfold(kf, kernel_size=k, padding=pad)  
        v_u = F.unfold(v,  kernel_size=k, padding=pad)  
        m_u = F.unfold(mask, kernel_size=k, padding=pad) 

         
        L = q_u.shape[-1]
        Cr = q.shape[1]

        q_u = q_u.view(B, Cr, K2, L).permute(0, 3, 1, 2)  
        k_u = k_u.view(B, Cr, K2, L).permute(0, 3, 1, 2)  
        v_u = v_u.view(B,  C, K2, L).permute(0, 3, 1, 2) 
        m_u = m_u.view(B,  1, K2, L).permute(0, 3, 1, 2)  

        #  Modified CAM: distanza euclidea dal patch centrale verso tutti i vicini 
        q_c = q_u[:, :, :, center_idx]                      
        diff = q_c.unsqueeze(-1) - k_u                       
        dist2 = (diff * diff).sum(dim=2)                     
        dist = torch.sqrt(dist2 + 1e-8)                      # euclidea

      
        mu  = dist.mean(dim=-1, keepdim=True)                
        std = dist.std(dim=-1, keepdim=True)                
        std = std.clamp_min(1e-6)

  
        s = torch.tanh(-(dist - mu) / std)                   

         # Maschera: invalida i pixel non validi
        invalid = (m_u.squeeze(2) < 0.5)                     
        s = s.masked_fill(invalid, float('-inf'))

        # Caso limite: tutti invalidi
        all_invalid = invalid.all(dim=-1, keepdim=True)     
        s = torch.where(all_invalid, torch.zeros_like(s), s)

        # Softmax con temperatura
        att = F.softmax(s / self.tau, dim=-1)                

       
        out_local = (att.unsqueeze(2) * v_u).sum(dim=-1)     

        
        out = out_local.permute(0, 2, 1).contiguous().view(B, C, H, W)
        out = self.proj(out)

        # Gating: usa CAM solo nel buco
        hole = 1.0 - mask
        return out * hole + feats * mask

"""Inpainting Decoder"""

class InpaintingDecoder(nn.Module):
    def __init__(self, in_ch=256):
        super(InpaintingDecoder, self).__init__()

        def conv_block(in_c, out_c):
            return nn.Sequential(
                nn.ReflectionPad2d(1),
                nn.Conv2d(in_c, out_c, kernel_size=3, stride=1, padding=0),
                nn.ELU(inplace=True)
            )

        self.decoder = nn.Sequential(

            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.ELU(inplace=True),
            conv_block(128, 128),

            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ELU(inplace=True),
            conv_block(64, 64),

            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ELU(inplace=True),
            conv_block(32, 3),
        )

    def forward(self, x):
        return self.decoder(x)

"""PEPSINet"""


class PEPSINet(nn.Module):
    def __init__(self, feat_channels: int = 256, k_cam: int = 3, tau_cam: float = 0.5,
                 out_act: str = "sigmoid"):

        super().__init__()

        self.encoder         = Encoder(in_channels=4)
        self.coarse_decoder  = CoarseDecoder()
        self.cam_light       = CAMLightModified(channels=feat_channels, k=k_cam, tau=tau_cam)
        self.fuse            = nn.Conv2d(feat_channels * 2, feat_channels, kernel_size=1, bias=True)
        self.inpaint_decoder = InpaintingDecoder(in_ch=feat_channels)
        self.out_act         = out_act

    def forward(self, image: torch.Tensor, mask: torch.Tensor):
         
        x_in = torch.cat([image, mask], dim=1)
        feat = self.encoder(x_in)
        # Coarse output
        coarse_out = self.coarse_decoder(feat)

        mask_feat = F.interpolate((mask > 0.5).float(), size=feat.shape[-2:], mode='nearest')  
        feat_cam  = self.cam_light(feat, mask_feat)

        fused = self.fuse(torch.cat([feat, feat_cam], dim=1))

        final_out = self.inpaint_decoder(fused)
        # Output activation
        if self.out_act == "sigmoid":
            coarse_out = torch.sigmoid(coarse_out)
            final_out = torch.sigmoid(final_out)
        elif self.out_act == "tanh":
            coarse_out = (torch.tanh(coarse_out) + 1) / 2
            final_out = (torch.tanh(final_out) + 1) / 2
        else:
            coarse_out = coarse_out.clamp(0,1)
            final_out = final_out.clamp(0,1)

        return coarse_out, final_out