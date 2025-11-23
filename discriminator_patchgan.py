import torch
import torch.nn as nn
from torchinfo import summary


def conv_block(in_c, out_c, stride=2):
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, kernel_size=4, stride=stride, padding=1),
        nn.BatchNorm2d(out_c),
        nn.LeakyReLU(0.2, inplace=True)
    )


class PatchGANDiscriminator(nn.Module):
    def __init__(self):
        super(PatchGANDiscriminator, self).__init__()

        self.model = nn.Sequential(
            nn.Conv2d(6, 64, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),

            conv_block(64, 128),
            conv_block(128, 256),
            conv_block(256, 512),

            nn.Conv2d(512, 1, 4, 1, 1)
        )

    def forward(self, noisy_img, denoised_img):
        x = torch.cat([noisy_img, denoised_img], dim=1)
        return self.model(x)


if __name__ == "__main__":
    model = PatchGANDiscriminator()
    print("\n===== DISCRIMINATOR ARCHITECTURE SUMMARY =====")
    summary(model, input_size=[(1, 3, 256, 256), (1, 3, 256, 256)])
