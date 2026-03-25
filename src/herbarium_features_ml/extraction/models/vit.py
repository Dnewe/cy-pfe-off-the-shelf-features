import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F

import torch
from torchvision.models.vision_transformer import vit_b_16


class ViTBackbone(nn.Module):
    NAME = "vit_b_16"
    NUM_LAYER = 12

    def __init__(self, tap_layer=6, use_cls_token=True):
        super().__init__()
        self.vit = vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        self.tap_layer = tap_layer
        self.use_cls_token = use_cls_token

    def l2_normalize_vit(self, x):
        """x: [B, P, E] normalize each embedding dimension independently"""
        x = F.normalize(x, p=2, dim=1) # across patches
        return x  # shape: [B, P, E]

    def forward(self, x):
        # patch embedding
        x = self.vit._process_input(x)
        n = x.shape[0]
        cls_token = self.vit.class_token.expand(n, -1, -1)
        x = torch.cat((cls_token, x), dim=1)
        # positional encoding
        x = x + self.vit.encoder.pos_embedding
        # transformer blocks
        for i, block in enumerate(self.vit.encoder.layers):
            x = block(x)
            if i+1 == self.tap_layer:
                break
        return self.l2_normalize_vit(x)