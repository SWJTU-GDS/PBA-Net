import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class FeatureExtractor(nn.Module):
    def __init__(self, feature_dim=512, pretrained=False):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.model = resnet18(weights=weights)
        self.model.fc = nn.Linear(self.model.fc.in_features, feature_dim)

    def forward(self, input_frames):
        # Flatten the leading dimensions, retaining [C, H, W].
        input_frames = input_frames.reshape(-1, *input_frames.shape[-3:])
        return self.model(input_frames)
