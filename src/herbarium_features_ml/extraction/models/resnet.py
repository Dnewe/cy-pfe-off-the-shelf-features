import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F


class CNNBackbone(nn.Module):
    NAME = "resnet50"
    NUM_LAYER = 4

    def __init__(self, tap_layer=3):
        super().__init__()
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

        # Keep layers explicitly
        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layers = [
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
            resnet.layer4
        ]

        self.tap_layer = tap_layer

    def l2_normalize_cnn(self, x):
        """x: [B, C, S, S] normalize each channel independently"""
        B, C, S, _ = x.shape
        x = x.view(B, C, -1) # -> [B, C, S*S]
        x = F.normalize(x, p=2, dim=2) # along spatial dimension
        return x  # shape: [B, C, S*S]

    def forward(self, x):
        x = self.stem(x)

        for i, block in enumerate(self.layers):
            x = block(x)
            if i+1 == self.tap_layer:
                break

        return self.l2_normalize_cnn(x)

