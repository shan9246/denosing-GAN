# test.py
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
import math
import csv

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
