# Lightweight-Occlusion-Removal

Progetto di image inpainting basato su PEPSI++.  
L’obiettivo è ricostruire le parti mancanti di un’immagine usando reti leggere.

---

##  Come funziona
- Le immagini vengono mascherate con diverse strategie (blocchi, freeform, ecc.).
- Il modello riceve in input l’immagine bucata + la maschera.
- La rete ricostruisce l’output completo.
- Si valutano qualità e realismo con metriche (PSNR, SSIM, LPIPS, FID).

---

##  Struttura del progetto
- `data/` →  generatori di maschere  
- `Places/` dataset con train val e test, link = https://drive.google.com/drive/folders/1LoFAnoiKQycGSQTCqxKNtcHvT9-oqk-8?usp=share_link
- `Coco/` dataset , link = https://drive.google.com/drive/folders/15IJDl0s3VtO-duwrNnbhVli06pnjzlMf?usp=share_link
- `network/` → modelli (PEPSINet, PConvUNet, Discriminator) e funzioni di loss  
- `train/` → notebook di training (baseline, PEPSI++, PConv)  
- `eval/` → valutazione quantitativa  
- `test.ipynb` → inferenza su dataset senza ground truth  
- `results/` → output salvati   
- `losses.ipynb` per provare diverse combinazioni di loss
---

##  Come usarlo
1. **Training**: aprire uno dei notebook in `train/`  
   - `Train_Baseline_PEPSI.ipynb` → L1 + Perceptual  
   - `Train_PEPSIpp.ipynb` → L1 + Perceptual + Adversarial  
   - `Train_PConv.ipynb` → L1 + Perceptual + Style + TV  

2. **Valutazione**: usare `Run_Eval.ipynb` per calcolare PSNR, SSIM, LPIPS, FID.  

3. **Test**: con `Test.ipynb` si generano immagini ricostruite senza ground truth.

---

##  Esperimenti con le loss
- **Baseline**: L1 + Perceptual  
- **PEPSI++**: L1 + Perceptual + Adversarial  
- **PConv-style**: L1 + Perceptual + Style + TV  
- Combinazioni tra L1, Perceptual e Adversarial

---

##  Riferimenti
- Ahn et al., *PEPSI: Fast Image Inpainting with Parallel Decoding*, ICCV 2019  
- Liu et al., *Image Inpainting for Irregular Holes Using Partial Convolutions*, ECCV 2018  
- Yu et al., *Generative Image Inpainting with Contextual Attention*, CVPR 2018  
