import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# Verify GPU availability
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Custom Dataset for loading image pairs
class ImageDataset(Dataset):
    def __init__(self, csv_path, img_size=(512, 512)):
        self.df = pd.read_csv(csv_path)
        self.img_size = img_size
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        noisy_path = self.df.iloc[idx]['noisy_path']
        clean_path = self.df.iloc[idx]['clean_path']
        
        # Load and preprocess noisy image
        noisy_img = Image.open(noisy_path).convert('L')  # Ensure grayscale
        noisy_img = noisy_img.resize(self.img_size, Image.Resampling.LANCZOS)  # High-quality resizing
        noisy_img = np.array(noisy_img) / 255.0
        noisy_img = torch.FloatTensor(noisy_img).unsqueeze(0)  # Shape: (1, 512, 512)
        print(f"Noisy image shape: {noisy_img.shape}, Min: {noisy_img.min()}, Max: {noisy_img.max()}")  # Debug
        
        # Load and preprocess clean image
        clean_img = Image.open(clean_path).convert('L')  # Ensure grayscale
        clean_img = clean_img.resize(self.img_size, Image.Resampling.LANCZOS)
        clean_img = np.array(clean_img) / 255.0
        clean_img = torch.FloatTensor(clean_img).unsqueeze(0)  # Shape: (1, 512, 512)
        print(f"Clean image shape: {clean_img.shape}, Min: {clean_img.min()}, Max: {clean_img.max()}")  # Debug
        
        return noisy_img, clean_img

# Generator model
class Generator(nn.Module):
    def __init__(self, img_size=512):
        super(Generator, self).__init__()
        self.main = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.main(x)

# Discriminator model (adjusted for 512x512 with downsampling)
class Discriminator(nn.Module):
    def __init__(self, img_size=512):
        super(Discriminator, self).__init__()
        self.img_size = img_size
        self.main = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, stride=2),  # Downsample by 2 (256x256)
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, stride=2),  # Downsample by 2 (128x128)
            nn.ReLU(),
            nn.Flatten(),  # Flattens to (batch_size, 128 * 128 * 128)
            nn.Linear(128 * 128 * 128, 1),  # Input size based on 128x128 spatial dimensions
            nn.Sigmoid()
        )
    
    def forward(self, x):
        print(f"Discriminator input shape: {x.shape}")  # Debug
        x = self.main(x)
        print(f"Discriminator output shape: {x.shape}")  # Debug
        return x

# Training function with comparison and model saving
def train_gan(generator, discriminator, dataloader, epochs=10):
    g_optimizer = optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    d_optimizer = optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    criterion = nn.BCELoss()
    
    generator.to(device)
    discriminator.to(device)
    
    for epoch in range(epochs):
        for i, (noisy_batch, clean_batch) in enumerate(dataloader):
            noisy_batch = noisy_batch.to(device)
            clean_batch = clean_batch.to(device)
            batch_size = noisy_batch.size(0)
            
            # Train Discriminator
            d_optimizer.zero_grad()
            real_labels = torch.ones(batch_size, 1).to(device)
            fake_labels = torch.zeros(batch_size, 1).to(device)
            
            outputs_real = discriminator(clean_batch)
            d_loss_real = criterion(outputs_real, real_labels)
            
            generated_images = generator(noisy_batch)
            outputs_fake = discriminator(generated_images.detach())
            d_loss_fake = criterion(outputs_fake, fake_labels)
            
            d_loss = (d_loss_real + d_loss_fake) / 2
            d_loss.backward()
            d_optimizer.step()
            
            # Train Generator
            g_optimizer.zero_grad()
            outputs = discriminator(generated_images)
            g_loss = criterion(outputs, real_labels)
            g_loss.backward()
            g_optimizer.step()
        
        print(f"Epoch [{epoch+1}/{epochs}], D Loss: {d_loss.item():.4f}, G Loss: {g_loss.item():.4f}")
        
        # Display comparison every epoch
        if epoch % 1 == 0:
            compare_images(noisy_batch, clean_batch, generator, epoch)
    
    # Save models
    torch.save(generator.state_dict(), 'generator_model.pth')
    torch.save(discriminator.state_dict(), 'discriminator_model.pth')
    torch.save({
        'generator_state_dict': generator.state_dict(),
        'discriminator_state_dict': discriminator.state_dict(),
    }, 'gan_model.pth')
    print("Models saved: 'generator_model.pth', 'discriminator_model.pth', 'gan_model.pth'")

# Function to compare noisy, generated, and clean images
def compare_images(noisy_batch, clean_batch, generator, epoch):
    with torch.no_grad():
        noisy_img = noisy_batch[0].unsqueeze(0).to(device)
        clean_img = clean_batch[0].unsqueeze(0).to(device)
        generated_img = generator(noisy_img).cpu().numpy()
    
    noisy_img = noisy_img.cpu().numpy()
    clean_img = clean_img.cpu().numpy()
    
    plt.figure(figsize=(10, 3))
    plt.subplot(1, 3, 1)
    plt.imshow(noisy_img[0, 0], cmap='gray')
    plt.title('Noisy')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(generated_img[0, 0], cmap='gray')
    plt.title('Generated (Denoised)')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.imshow(clean_img[0, 0], cmap='gray')
    plt.title('Clean')
    plt.axis('off')
    
    plt.suptitle(f'Epoch {epoch+1}')
    plt.show()

# Main execution
if __name__ == "__main__":
    # Load data
    csv_path = r"D:\CV_project\Book1.csv"  # Update to your actual CSV path
    img_size = (512, 512)  # Adjusted for the uploaded images
    dataset = ImageDataset(csv_path, img_size=img_size)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)  # Reduced batch_size for memory
    
    # Build models
    generator = Generator(img_size=img_size[0])
    discriminator = Discriminator(img_size=img_size[0])
    
    # Train the GAN
    train_gan(generator, discriminator, dataloader, epochs=5)