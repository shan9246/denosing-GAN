# 🧹 Denoising GAN Using ResNet18 + SqueezeNet Generator & PatchGAN Discriminator

This repository contains an advanced **Image Denoising GAN** designed to remove noise from images while preserving fine structural and perceptual details.  
The model uses a **Hybrid Dual-Backbone Generator (ResNet18 + SqueezeNet)** and a **PatchGAN Discriminator**, trained using **Adversarial Loss, MSE Loss, and Perceptual / Precision Loss**.

---

## 🚀 Key Features
- ✔️ Hybrid Generator combining **ResNet18 + SqueezeNet**
- ✔️ **PatchGAN Discriminator** for sharper and texture-consistent results
- ✔️ Multi-loss learning:
  - Adversarial Loss → improves realism  
  - MSE Loss → improves pixel accuracy  
  - Perceptual / Precision Loss → preserves structure and perceptual quality  
- ✔️ Works on both **natural** and **medical image datasets**
- ✔️ Produces high-quality denoised outputs

---

## 🧠 Architecture

### 🟢 Generator
Uses:
- **ResNet18** → deep contextual feature extraction  
- **SqueezeNet** → lightweight high-speed spatial learning  

Both feature representations are fused to reconstruct clean denoised images.

### 🔴 PatchGAN Discriminator
Instead of classifying the whole image, PatchGAN evaluates image quality patch-wise to enforce:
- sharper details  
- local texture consistency  
- realistic outputs

📂 Project Structure
```markdown
  ├── Data_loader.py                 # Dataset loading and preprocessing
├── GAN noisy and denoising.py     # Script for GAN noise addition & denoising
├── README.md                      # Project documentation
├── discriminator_patchgan.py      # PatchGAN discriminator implementation
├── generator_resnet18.py          # Generator based on ResNet18
├── generators_squeezenet.py       # Generator based on SqueezeNet + fusion
├── main_traning_testing.py        # Training + testing combined pipeline
├── testing_code.py                # Separate testing script


---

## 📁 Project Structure


