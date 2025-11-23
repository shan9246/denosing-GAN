import torch
import torch.nn as nn
import torchvision.models as models
from torchinfo import summary


# --- Upsampling Block ---
class UpsampleBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(UpsampleBlock, self).__init__()
        self.block = nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.block(x)


# --- Generator using SqueezeNet Encoder ---
class SqueezeNetGenerator(nn.Module):
    def __init__(self):
        super(SqueezeNetGenerator, self).__init__()

        sq = models.squeezenet1_1(weights=models.SqueezeNet1_1_Weights.IMAGENET1K_V1)

        features = sq.features

        # -----------------------------------------
        # Split SqueezeNet layers as Encoder blocks
        # -----------------------------------------
        # Input: (3, 256, 256)

        self.enc1 = nn.Sequential(*features[0:3])    # conv1 + relu + maxpool          (64 channels)
        self.enc2 = nn.Sequential(*features[3:5])    # fire2 + fire3                   (128 channels)
        self.enc3 = nn.Sequential(*features[5:7])    # fire4 + maxpool                 (256 channels)
        self.enc4 = nn.Sequential(*features[7:10])   # fire5, fire6, fire7             (384 channels)
        self.enc5 = nn.Sequential(*features[10:13])  # fire8, maxpool, fire9           (512 channels)

        # -----------------------------------------
        # Decoder (mirroring channels from encoder)
        # -----------------------------------------
        self.up1 = UpsampleBlock(512, 256)
        self.up2 = UpsampleBlock(256 + 384, 128)
        self.up3 = UpsampleBlock(128 + 256, 96)
        self.up4 = UpsampleBlock(96 + 128, 64)

        self.up5 = nn.Sequential(
            nn.ConvTranspose2d(64 + 64, 32, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, kernel_size=3, padding=1),
            nn.Sigmoid()   # final output 0..1
        )

    def forward(self, x):

        # ----- Encoder -----
        e1 = self.enc1(x)   # 64
        e2 = self.enc2(e1)  # 128
        e3 = self.enc3(e2)  # 256
        e4 = self.enc4(e3)  # 384
        e5 = self.enc5(e4)  # 512

        # ----- Decoder -----
        d1 = self.up1(e5)
        d1 = torch.cat([d1, e4], dim=1)  # (256 + 384)

        d2 = self.up2(d1)
        d2 = torch.cat([d2, e3], dim=1)  # (128 + 256)

        d3 = self.up3(d2)
        d3 = torch.cat([d3, e2], dim=1)  # (96 + 128)

        d4 = self.up4(d3)
        d4 = torch.cat([d4, e1], dim=1)  # (64 + 64)

        out = self.up5(d4)
        return out


if __name__ == "__main__":
    model = SqueezeNetGenerator()
    print("\n===== SQUEEZENET GENERATOR SUMMARY =====")
    summary(model, input_size=(1, 3, 256, 256))
