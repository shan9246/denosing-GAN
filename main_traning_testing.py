# train.py
import os
import random
import pickle
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models
from torchvision.utils import save_image
from PIL import Image
import numpy as np

# ----------------------------
# Import your model files here
# Make sure generator_resnet18.py and discriminator_patchgan.py are in same dir
# ----------------------------
from generator_resnet18 import ResNet18Generator
from discriminator_patchgan import PatchGANDiscriminator

# ----------------------------
# Config / Hyperparams
# ----------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
torch.manual_seed(SEED)
random.seed(SEED)

root_dir = r'D:\Personal Projects\CV_project\Denoising_GAN\Data_set'  # change if needed
batch_size = 8
num_epochs = 100
lr = 2e-4
betas = (0.5, 0.999)
save_dir = "training_outputs"
os.makedirs(save_dir, exist_ok=True)
samples_dir = os.path.join(save_dir, "epoch_samples")
models_dir = os.path.join(save_dir, "models")
os.makedirs(samples_dir, exist_ok=True)
os.makedirs(models_dir, exist_ok=True)

log_txt_path = os.path.join(save_dir, "training_log.txt")
pickle_path = os.path.join(save_dir, "loss_history.pkl")

# Loss weights (tune as needed)
lam_adv = 1.0
lam_recon = 100.0
lam_perc = 10.0

# ----------------------------
# Dataset (your code included)
# ----------------------------
class DenoisingDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.noise_dir = os.path.join(root_dir, 'gaussian_noise')
        self.gt_dir = os.path.join(root_dir, 'ground_truth')
        self.transform = transform
        self.image_names = sorted(os.listdir(self.noise_dir))

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        noise_path = os.path.join(self.noise_dir, self.image_names[idx])
        gt_path = os.path.join(self.gt_dir, self.image_names[idx])

        noisy_img = Image.open(noise_path).convert('RGB')
        gt_img = Image.open(gt_path).convert('RGB')

        if self.transform:
            noisy_img = self.transform(noisy_img)
            gt_img = self.transform(gt_img)

        return noisy_img, gt_img

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
])

full_dataset = DenoisingDataset(root_dir=root_dir, transform=transform)
total_size = len(full_dataset)
test_size = 20
train_size = total_size - test_size
train_dataset, test_dataset = random_split(full_dataset, [train_size, test_size], generator=torch.Generator().manual_seed(SEED))
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
val_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

print(f"Total images: {total_size}, Train: {len(train_dataset)}, Val: {len(test_dataset)}")

# ----------------------------
# Perceptual (VGG16) feature extractor
# ----------------------------
class VGG16FeatureExtractor(nn.Module):
    """
    Returns feature maps from selected VGG16 layers (relu1_2, relu2_2, relu3_3, relu4_3 optionally).
    We'll use relu3_3 output (index up to layer 16) as perceptual representation by default,
    but compute L1 across a set for stronger signal.
    """
    def __init__(self, use_layers=('3', '8', '15')):  # '3'->relu1_2, '8'->relu2_2, '15'->relu3_3
        super().__init__()
        vgg_pretrained = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features.eval()
        for p in vgg_pretrained.parameters():
            p.requires_grad = False
        self.vgg = vgg_pretrained
        self.use_layers = [int(x) for x in use_layers]

    def forward(self, x):
        feats = []
        for idx, layer in enumerate(self.vgg):
            x = layer(x)
            if idx in self.use_layers:
                feats.append(x)
            # optional early stop
            if idx >= max(self.use_layers):
                break
        return feats

# ----------------------------
# Initialize models, losses, optimizers
# ----------------------------
G = ResNet18Generator().to(DEVICE)
D = PatchGANDiscriminator().to(DEVICE)

# Loss functions
bce_loss = nn.BCEWithLogitsLoss().to(DEVICE)  # discriminator outputs raw logits
mse_loss = nn.MSELoss().to(DEVICE)
l1_loss = nn.L1Loss().to(DEVICE)

vgg_extractor = VGG16FeatureExtractor().to(DEVICE)

opt_G = optim.Adam(G.parameters(), lr=lr, betas=betas)
opt_D = optim.Adam(D.parameters(), lr=lr, betas=betas)

# For labels - PatchGAN outputs spatial map; use same shape for labels
def get_target(label_value, output_tensor):
    return torch.full_like(output_tensor, fill_value=label_value, device=DEVICE)

# ----------------------------
# Training bookkeeping
# ----------------------------
best_val_loss = float('inf')
history = {
    'train_adv_loss': [],
    'train_recon_loss': [],
    'train_perc_loss': [],
    'train_total_loss': [],
    'val_adv_loss': [],
    'val_recon_loss': [],
    'val_perc_loss': [],
    'val_total_loss': []
}

def log_to_file(text):
    with open(log_txt_path, 'a') as f:
        f.write(text + '\n')
    print(text)

# initial log header
log_to_file(f"Training started: {datetime.now().isoformat()}")
log_to_file(f"Device: {DEVICE}, Total images: {total_size}, Train: {train_size}, Val: {test_size}")
log_to_file(f"Loss weights -> adv: {lam_adv}, recon: {lam_recon}, perc: {lam_perc}\n")

# ----------------------------
# Utility: perceptual loss (sum L1 over feature maps)
# ----------------------------
def perceptual_loss(y_pred, y_true):
    # VGG expects inputs in range [0,1] normalized with ImageNet mean/std
    # Our images are 0..1 from transforms.ToTensor(). Normalize before feeding to VGG.
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1,3,1,1)
    std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1,3,1,1)
    y_pred_norm = (y_pred - mean) / std
    y_true_norm = (y_true - mean) / std

    f_pred = vgg_extractor(y_pred_norm)
    f_true = vgg_extractor(y_true_norm)
    loss = 0.0
    for a, b in zip(f_pred, f_true):
        loss = loss + l1_loss(a, b)
    return loss

# ----------------------------
# Training loop
# ----------------------------
for epoch in range(1, num_epochs + 1):
    G.train()
    D.train()

    running_adv = 0.0
    running_recon = 0.0
    running_perc = 0.0
    running_total = 0.0
    num_batches = 0

    for noisy, gt in train_loader:
        noisy = noisy.to(DEVICE)
        gt = gt.to(DEVICE)

        # ---------------------
        # Train Discriminator
        # ---------------------
        opt_D.zero_grad()
        # Real pairs (noisy + gt) => label 1
        D_real = D(noisy, gt)
        real_label = get_target(1.0, D_real)
        loss_D_real = bce_loss(D_real, real_label)

        # Fake pairs (noisy + G(noisy)) => label 0
        with torch.no_grad():
            fake_images = G(noisy)
        D_fake = D(noisy, fake_images)
        fake_label = get_target(0.0, D_fake)
        loss_D_fake = bce_loss(D_fake, fake_label)

        loss_D = (loss_D_real + loss_D_fake) * 0.5
        loss_D.backward()
        opt_D.step()

        # ---------------------
        # Train Generator
        # ---------------------
        opt_G.zero_grad()
        gen_images = G(noisy)

        # Adversarial loss (want D(noisy, gen) -> 1)
        D_gen = D(noisy, gen_images)
        valid_label = get_target(1.0, D_gen)
        loss_G_adv = bce_loss(D_gen, valid_label)

        # Reconstruction loss (MSE)
        loss_G_recon = mse_loss(gen_images, gt)

        # Perceptual loss
        loss_G_perc = perceptual_loss(gen_images, gt)

        loss_G_total = lam_adv * loss_G_adv + lam_recon * loss_G_recon + lam_perc * loss_G_perc
        loss_G_total.backward()
        opt_G.step()

        running_adv += loss_G_adv.item()
        running_recon += loss_G_recon.item()
        running_perc += loss_G_perc.item()
        running_total += loss_G_total.item()
        num_batches += 1

    # average training losses
    train_adv = running_adv / num_batches
    train_recon = running_recon / num_batches
    train_perc = running_perc / num_batches
    train_total = running_total / num_batches

    history['train_adv_loss'].append(train_adv)
    history['train_recon_loss'].append(train_recon)
    history['train_perc_loss'].append(train_perc)
    history['train_total_loss'].append(train_total)

    # ----------------------------
    # Validation
    # ----------------------------
    G.eval()
    D.eval()
    val_running_adv = 0.0
    val_running_recon = 0.0
    val_running_perc = 0.0
    val_running_total = 0.0
    val_batches = 0

    # pick one random sample index from val set to save per epoch (global index inside val dataset)
    rand_idx = random.randint(0, len(val_loader.dataset) - 1)
    sample_saved = False

    with torch.no_grad():
        for batch_idx, (noisy, gt) in enumerate(val_loader):
            noisy = noisy.to(DEVICE)
            gt = gt.to(DEVICE)

            gen_images = G(noisy)

            # adversarial loss for generator (as validation metric)
            D_gen = D(noisy, gen_images)
            valid_label = get_target(1.0, D_gen)
            v_adv = bce_loss(D_gen, valid_label)

            v_recon = mse_loss(gen_images, gt)
            v_perc = perceptual_loss(gen_images, gt)

            v_total = lam_adv * v_adv + lam_recon * v_recon + lam_perc * v_perc

            val_running_adv += v_adv.item()
            val_running_recon += v_recon.item()
            val_running_perc += v_perc.item()
            val_running_total += v_total.item()
            val_batches += 1

            # Save a single random sample image for this epoch (noisy | gen | gt)
            # Determine if this batch contains the chosen random idx:
            global_start = batch_idx * val_loader.batch_size
            global_end = global_start + noisy.size(0)
            if (not sample_saved) and (rand_idx >= global_start and rand_idx < global_end):
                local_idx = rand_idx - global_start
                noisy_sample = noisy[local_idx:local_idx+1]  # keep batch dim
                gen_sample = gen_images[local_idx:local_idx+1]
                gt_sample = gt[local_idx:local_idx+1]
                # concat horizontally: [noisy | gen | gt]
                concat = torch.cat([noisy_sample, gen_sample, gt_sample], dim=0)  # (3, C, H, W)
                # save_image expects (B,C,H,W) -> so save each as separate row, we will tile them vertically
                # Instead we will save as a single image: stack along width
                # convert to a single-row image by concatenation along width:
                # create a tensor of shape (1, C, H, 3*W)
                def concat_horiz(tensors):
                    # tensors: list of (1,C,H,W)
                    batch = tensors[0]
                    arrs = [t.squeeze(0) for t in tensors]  # (C,H,W)
                    return torch.cat(arrs, dim=2).unsqueeze(0)  # (1,C,H,3W)

                row = concat_horiz([noisy_sample, gen_sample, gt_sample])
                sample_path = os.path.join(samples_dir, f"epoch_{epoch:03d}_sample.png")
                save_image(row, sample_path)
                sample_saved = True
                log_to_file(f"Saved epoch sample image: {sample_path}")

    # average val losses
    val_adv = val_running_adv / max(1, val_batches)
    val_recon = val_running_recon / max(1, val_batches)
    val_perc = val_running_perc / max(1, val_batches)
    val_total = val_running_total / max(1, val_batches)

    history['val_adv_loss'].append(val_adv)
    history['val_recon_loss'].append(val_recon)
    history['val_perc_loss'].append(val_perc)
    history['val_total_loss'].append(val_total)

    # ----------------------------
    # Save pickle of history each epoch
    # ----------------------------
    with open(pickle_path, 'wb') as pf:
        pickle.dump(history, pf)

    # ----------------------------
    # Save best models (based on val_total)
    # ----------------------------
    saved_message = ""
    if val_total < best_val_loss:
        best_val_loss = val_total
        g_save_path = os.path.join(models_dir, f"generator_epoch_{epoch:03d}_val_{val_total:.6f}.pth")
        d_save_path = os.path.join(models_dir, f"discriminator_epoch_{epoch:03d}_val_{val_total:.6f}.pth")
        torch.save(G.state_dict(), g_save_path)
        torch.save(D.state_dict(), d_save_path)
        saved_message = f" **Saved best models at epoch {epoch} (val_total={val_total:.6f})**"
        log_to_file(saved_message)

    # ----------------------------
    # Append epoch summary to training log
    # ----------------------------
    epoch_summary = (
        f"Epoch [{epoch}/{num_epochs}] "
        f"Train -> adv: {train_adv:.6f}, recon: {train_recon:.6f}, perc: {train_perc:.6f}, total: {train_total:.6f} | "
        f"Val   -> adv: {val_adv:.6f}, recon: {val_recon:.6f}, perc: {val_perc:.6f}, total: {val_total:.6f}"
    )
    log_to_file(epoch_summary)
    if saved_message:
        log_to_file(saved_message)

# final save of history/pickle already updated each epoch
log_to_file("Training finished.")
log_to_file(f"All outputs saved under: {os.path.abspath(save_dir)}")


from generator_resnet18 import ResNet18Generator     # <-- Import your generator
# discriminator is NOT needed for inference


# -------------------------
# PSNR FUNCTION
# -------------------------
def psnr(pred, target):
    """
    pred, target: (1,3,H,W) tensors in [0,1]
    returns PSNR value
    """
    mse = F.mse_loss(pred, target).item()
    if mse == 0:
        return 100
    return 20 * math.log10(1.0 / math.sqrt(mse))


# -------------------------
# Dataset (from training code)
# -------------------------
class DenoisingDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir, transform=None):
        self.noise_dir = os.path.join(root_dir, 'gaussian_noise')
        self.gt_dir = os.path.join(root_dir, 'ground_truth')
        self.transform = transform
        self.image_names = sorted(os.listdir(self.noise_dir))

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        noise_path = os.path.join(self.noise_dir, self.image_names[idx])
        gt_path = os.path.join(self.gt_dir, self.image_names[idx])

        noisy_img = Image.open(noise_path).convert('RGB')
        gt_img = Image.open(gt_path).convert('RGB')

        if self.transform:
            noisy_img = self.transform(noisy_img)
            gt_img = self.transform(gt_img)

        return noisy_img, gt_img, self.image_names[idx]


# -------------------------
# MAIN TESTING SCRIPT
# -------------------------
if __name__ == "__main__":

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # -------- CHANGE THIS -----------
    root_dir = r'D:\Personal Projects\CV_project\Denoising_GAN\Data_set'
    best_gen_path = r'training_outputs\models\generator_epoch_???_val_xxxxx.pth'
    # ---------------------------------

    # Transforms
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])

    # Full dataset
    full_dataset = DenoisingDataset(root_dir=root_dir, transform=transform)
    total_size = len(full_dataset)

    # Test = last 20 samples (same split used in training)
    test_size = 20
    test_dataset = torch.utils.data.Subset(full_dataset, range(total_size - test_size, total_size))
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    # Load Generator
    print("Loading generator:", best_gen_path)
    G = ResNet18Generator().to(DEVICE)
    G.load_state_dict(torch.load(best_gen_path, map_location=DEVICE))
    G.eval()

    # Output folder
    output_dir = "test_outputs"
    os.makedirs(output_dir, exist_ok=True)

    # For saving PSNR values
    psnr_csv_path = os.path.join(output_dir, "psnr_results.csv")
    psnr_values = []

    # Testing loop
    print("Running inference on test dataset...")

    with torch.no_grad():
        for i, (noisy, gt, name) in enumerate(test_loader):

            noisy = noisy.to(DEVICE)
            gt = gt.to(DEVICE)

            # Generate
            gen = G(noisy)

            # Compute PSNR
            psnr_value = psnr(gen, gt)
            psnr_values.append([name[0], psnr_value])
            print(f"{name[0]} -> PSNR: {psnr_value:.4f} dB")

            # Save comparison image
            # Format:  Noisy | Generated | GT
            comparison = torch.cat([noisy, gen, gt], dim=3)  # concat along width
            save_path = os.path.join(output_dir, f"compare_{name[0]}")
            save_image(comparison, save_path)

    # Write PSNR CSV
    with open(psnr_csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Image Name", "PSNR (dB)"])
        writer.writerows(psnr_values)
    
    # Average PSNR
    avg_psnr = sum([x[1] for x in psnr_values]) / len(psnr_values)
    print("\n===============================")
    print(f"AVERAGE PSNR on Test Set: {avg_psnr:.4f} dB")
    print("===============================")

    print(f"\nResults saved in folder: {output_dir}")
    print(f"CSV saved: {psnr_csv_path}")