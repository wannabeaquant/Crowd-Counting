"""
CSRNet Model Implementation for Crowd Counting
Based on: https://github.com/leeyeehoo/CSRNet-pytorch

Paper: CSRNet: Dilated Convolutional Neural Networks for Understanding the Highly Congested Scenes
"""

import torch
import torch.nn as nn
from torchvision import models
from torch.nn import functional as F


class CSRNet(nn.Module):
    def __init__(self, load_weights=False):
        super(CSRNet, self).__init__()
        
        # Load pre-trained VGG16 as the frontend (first 10 layers)
        self.frontend_feat = [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512]
        self.backend_feat = [512, 512, 512, 256, 128, 64]
        
        self.frontend = make_layers(self.frontend_feat)
        self.backend = make_layers(self.backend_feat, in_channels=512, dilation=True)
        
        self.output_layer = nn.Conv2d(64, 1, kernel_size=1)
        
        if not load_weights:
            # Initialize weights
            try:
                from torchvision.models import VGG16_Weights
                mod = models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
            except:
                # Fallback for older versions
                mod = models.vgg16(pretrained=True)
            
            self._initialize_weights()
            
            # Copy weights from pre-trained VGG16 to frontend
            for i in range(len(self.frontend.state_dict().items())):
                list(self.frontend.state_dict().items())[i][1].data[:] = \
                    list(mod.state_dict().items())[i][1].data[:]
    
    def forward(self, x):
        x = self.frontend(x)
        x = self.backend(x)
        x = self.output_layer(x)
        return x
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)


def make_layers(cfg, in_channels=3, batch_norm=False, dilation=False):
    """
    Create layers for CSRNet
    
    Args:
        cfg: Configuration list for layers
        in_channels: Number of input channels
        batch_norm: Whether to use batch normalization
        dilation: Whether to use dilated convolutions
    """
    if dilation:
        d_rate = 2
    else:
        d_rate = 1
    
    layers = []
    for v in cfg:
        if v == 'M':
            layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
        else:
            conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=d_rate, dilation=d_rate)
            if batch_norm:
                layers += [conv2d, nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
            else:
                layers += [conv2d, nn.ReLU(inplace=True)]
            in_channels = v
    
    return nn.Sequential(*layers)


if __name__ == "__main__":
    # Test the model
    model = CSRNet()
    print("CSRNet Model Architecture:")
    print(model)
    
    # Test with a sample input
    sample_input = torch.randn(1, 3, 224, 224)
    output = model(sample_input)
    print(f"\nInput shape: {sample_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Expected crowd count: {output.sum().item():.2f}")
