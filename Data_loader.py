import os
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import random

# ----- Custom Dataset Class -----
class DenoisingDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.noise_dir = os.path.join(root_dir, 'gaussian_noise')
        self.gt_dir = os.path.join(root_dir, 'ground_truth')
        self.transform = transform

        # Sort image files to ensure correct pairing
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


# ----- Transforms -----
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
])

# ----- Load Full Dataset -----
root_dir = r'D:\Personal Projects\CV_project\Denoising_GAN\Data_set'  # change this to your dataset root path
full_dataset = DenoisingDataset(root_dir=root_dir, transform=transform)
total_size = len(full_dataset)

# ----- Split into Train/Test (687 / 20) -----
test_size = 20
train_size = total_size - test_size

train_dataset, test_dataset = random_split(
    full_dataset,
    [train_size, test_size],
    generator=torch.Generator().manual_seed(42)  # for reproducibility
)

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

print(f" Total images: {total_size}")
print(f" Training set: {len(train_dataset)} images")
print(f" Test set: {len(test_dataset)} images")


# ----- Display Some Samples -----
def show_samples(dataset, n=2, title="Dataset Samples"):
    plt.figure(figsize=(10, 4))
    for i in range(n):
        idx = random.randint(0, len(dataset) - 1)
        noisy, gt = dataset[idx]
        noisy_np = noisy.permute(1, 2, 0).numpy()
        gt_np = gt.permute(1, 2, 0).numpy()

        plt.subplot(2, n, i + 1)
        plt.imshow(noisy_np)
        plt.title(f"Noisy {idx}")
        plt.axis('off')

        plt.subplot(2, n, n + i + 1)
        plt.imshow(gt_np)
        plt.title(f"Ground Truth {idx}")
        plt.axis('off')

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.show()


# ----- Display Few Random Samples from Train and Test -----
show_samples(train_dataset, n=3, title="Training Set Samples")
show_samples(test_dataset, n=3, title="Test Set Samples")
