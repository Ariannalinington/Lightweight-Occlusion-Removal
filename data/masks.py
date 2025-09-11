# data/masks.py
# -*- coding: utf-8 -*-
"""
Funzioni per generare maschere di occlusione.
Usate per simulare diversi tipi di buchi durante il training di PEPSI++.
Ogni maschera restituisce un array [H,W] con valori 1=valido, 0=buco.
"""

import numpy as np
import cv2


def mask_center(h, w, rng: np.random.Generator):
    # Quadrato centrale
    m = np.ones((h, w), np.float32)
    side = int(0.5 * min(h, w))
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    m[y0:y0+side, x0:x0+side] = 0.0
    return m

def mask_square(h, w, rng: np.random.Generator):
    # Quadrato casuale
    m = np.ones((h, w), np.float32)
    side = int(rng.integers(int(0.2*min(h,w)), int(0.6*min(h,w))+1))
    y0 = int(rng.integers(0, max(1, h - side)))
    x0 = int(rng.integers(0, max(1, w - side)))
    m[y0:y0+side, x0:x0+side] = 0.0
    return m

def mask_random_blocks(h, w, rng: np.random.Generator):
    # Più blocchi rettangolari casuali
    m = np.ones((h, w), np.float32)
    nb = int(rng.integers(4, 13))
    for _ in range(nb):
        bh = int(rng.integers(int(0.05*h), max(int(0.25*h), int(0.05*h)+1)))
        bw = int(rng.integers(int(0.05*w), max(int(0.25*w), int(0.05*w)+1)))
        y0 = int(rng.integers(0, max(1, h - bh)))
        x0 = int(rng.integers(0, max(1, w - bw)))
        m[y0:y0+bh, x0:x0+bw] = 0.0
    return m

def mask_half(h, w, rng: np.random.Generator):
    # Metà immagine oscurata
    m = np.ones((h, w), np.float32)
    if rng.random() < 0.5:
        m[:, :w//2] = 0.0
    else:
        m[:, w//2:] = 0.0
    return m

def mask_irregular(h, w, rng: np.random.Generator):
     # Forme irregolari 
    m = np.ones((h, w), np.float32)

    k_ell = int(rng.integers(5, 16))
    for _ in range(k_ell):
        cy = int(rng.integers(0, h))
        cx = int(rng.integers(0, w))
        ax = int(rng.integers(max(1,int(0.03*w)), max(int(0.15*w),int(0.03*w)+1)))
        ay = int(rng.integers(max(1,int(0.03*h)), max(int(0.15*h),int(0.03*h)+1)))
        ang = float(rng.integers(0, 180))
        cv2.ellipse(m, (cx, cy), (ax, ay), ang, 0, 360, 0, -1)

    for _ in range(int(rng.integers(3, 9))):
        x1, y1 = int(rng.integers(0, w)), int(rng.integers(0, h))
        x2, y2 = int(rng.integers(0, w)), int(rng.integers(0, h))
        th = int(rng.integers(5, 26))
        cv2.line(m, (x1,y1), (x2,y2), 0, th)
    return m

def mask_freeform(h, w, rng: np.random.Generator):
    # Pennellate casuali 
    m = np.ones((h, w), np.float32)
    num_strokes = int(rng.integers(5, 16))
    for _ in range(num_strokes):
        num_points = int(rng.integers(3, 9))
        pts = []
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        pts.append((x, y))
        for _ in range(num_points-1):
            ang = rng.uniform(0, 2*np.pi)
            r = int(rng.integers(int(0.02*min(h,w)), int(0.12*min(h,w))+1))
            x = np.clip(x + int(r*np.cos(ang)), 0, w-1)
            y = np.clip(y + int(r*np.sin(ang)), 0, h-1)
            pts.append((x, y))
        thickness = int(rng.integers(8, 33))
        for p1, p2 in zip(pts[:-1], pts[1:]):
            cv2.line(m, p1, p2, 0, thickness)
        for p in pts:
            cv2.circle(m, p, thickness//2, 0, -1)
    return m

def mask_band_diagonal(h, w, rng: np.random.Generator):
    # Banda diagonale 
    m = np.ones((h, w), np.float32)
    center = int(rng.integers(int(0.2*h), int(0.8*h)))
    thickness = int(max(3, 0.05*min(h,w)))
    slope = h / max(1, w)
    for x in range(w):
        y = int(slope * x + (center - slope * (w//2)))
        y0, y1 = max(0, y - thickness), min(h, y + thickness)
        m[y0:y1, x] = 0.0
    return m


def make_mask(mask_type: str, h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    if mask_type == 'center':
        return mask_center(h, w, rng)
    elif mask_type == 'square':
        return mask_square(h, w, rng)
    elif mask_type == 'random_blocks':
        return mask_random_blocks(h, w, rng)
    elif mask_type == 'half':
        return mask_half(h, w, rng)
    elif mask_type == 'irregular':
        return mask_irregular(h, w, rng)
    elif mask_type == 'freeform':
        return mask_freeform(h, w, rng)
    elif mask_type == 'band_diagonal':
        return mask_band_diagonal(h, w, rng)
    else:
        raise ValueError(f"Unknown mask type: {mask_type}")