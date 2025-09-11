# data/dataloader.py
# -*- coding: utf-8 -*-
"""
Dataset per il training/valutazione di PEPSI++.

Carica immagini da una cartella e genera automaticamente maschere
(usando le funzioni in data/masks.py). Restituisce:
- gt   : ground truth [3,H,W]
- mask : maschera binaria [1,H,W] (1=valido, 0=buco)
- inp  : immagine bucata (gt * mask)
- path : percorso file
- mask_type : tipo di maschera usata
"""

import os, random, hashlib
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T
from .masks import make_mask

class InpaintingDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        img_size: int = 256,
        transform=None,

        mask_types=('square','freeform','center','half','random_blocks','irregular','band_diagonal'),

        fixed_mask_type: str | None = None,

        expand_per_mask: bool = False,

        k: int | None = None,
        shuffle: bool = False,
        seed: int = 123,

        deterministic_per_image: bool = True,
    ):
        self.root_dir = root_dir
        self.size = img_size
        self.mask_types = list(mask_types)
        self.fixed_mask_type = fixed_mask_type
        self.expand_per_mask = expand_per_mask
        self.seed = seed
        self.det = deterministic_per_image


        # Carica lista immagini
        exts = ('.jpg', '.jpeg', '.png', '.bmp')
        files = sorted([f for f in os.listdir(root_dir) if f.lower().endswith(exts)])
        if shuffle:
            rnd = random.Random(seed)
            rnd.shuffle(files)
        if k is not None:
            files = files[:k]

        if expand_per_mask:
            self.items = [(f, m) for f in files for m in self.mask_types]
        else:
            self.items = [(f, None) for f in files]

        self.transform = transform or T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor()
        ])

    def __len__(self):
        return len(self.items)

    def _rng_from(self, filename: str, mask_type: str):

        h = hashlib.blake2b(digest_size=8)
        h.update(str(self.seed).encode('utf-8'))
        h.update(filename.encode('utf-8'))
        h.update(mask_type.encode('utf-8'))
        seed_int = int.from_bytes(h.digest(), 'little', signed=False)
        return np.random.default_rng(seed_int)

    def _load_rgb(self, path):
        return Image.open(path).convert("RGB")

    def __getitem__(self, idx):
        fname, mtype_candidate = self.items[idx]
        path = os.path.join(self.root_dir, fname)

        # Ground truth
        img = self._load_rgb(path)
        gt = self.transform(img)  
        H, W = gt.shape[1], gt.shape[2]

        # decidi tipo di maschera
        if self.fixed_mask_type is not None:
            mtype = self.fixed_mask_type
        elif self.expand_per_mask and (mtype_candidate is not None):
            mtype = mtype_candidate
        else:
            if self.det:
                h = hashlib.blake2b(digest_size=8)
                h.update(str(self.seed).encode('utf-8'))
                h.update(fname.encode('utf-8'))
                seed_int = int.from_bytes(h.digest(), 'little', signed=False)
                idx_choice = seed_int % len(self.mask_types)
                mtype = self.mask_types[idx_choice]
            else:
                mtype = random.choice(self.mask_types)

        
        rng = self._rng_from(fname, mtype) if self.det else np.random.default_rng()

        # genera maschera (funzione make_mask da masks.py)
        m_np = make_mask(mtype, H, W, rng)       
        mask = torch.from_numpy(m_np).unsqueeze(0)  
        # Immagine bucata
        inp = gt * mask

        return {
            "gt": gt,
            "mask": mask,
            "inp": inp,
            "path": path,
            "mask_type": mtype,
        }