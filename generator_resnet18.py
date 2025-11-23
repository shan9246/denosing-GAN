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


# --- Generator: ResNet18 Encoder + Decoder ---
class ResNet18Generator(nn.Module):
    def __init__(self):
        super(ResNet18Generator, self).__init__()

        resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

        # Encoder
        self.enc1 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu) 
        self.enc2 = nn.Sequential(resnet.maxpool, resnet.layer1)
        self.enc3 = resnet.layer2
        self.enc4 = resnet.layer3
        self.enc5 = resnet.layer4

        # Decoder
        self.up1 = UpsampleBlock(512, 256)
        self.up2 = UpsampleBlock(512, 128)
        self.up3 = UpsampleBlock(256, 64)
        self.up4 = UpsampleBlock(128, 64)

        self.up5 = nn.Sequential(
            nn.ConvTranspose2d(128, 32, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        e5 = self.enc5(e4)

        d1 = self.up1(e5)
        d1 = torch.cat([d1, e4], dim=1)

        d2 = self.up2(d1)
        d2 = torch.cat([d2, e3], dim=1)

        d3 = self.up3(d2)
        d3 = torch.cat([d3, e2], dim=1)

        d4 = self.up4(d3)
        d4 = torch.cat([d4, e1], dim=1)

        out = self.up5(d4)
        return out


if __name__ == "__main__":
    model = ResNet18Generator()
    print("\n===== GENERATOR ARCHITECTURE SUMMARY =====")
    summary(model, input_size=(1, 3, 256, 256))
