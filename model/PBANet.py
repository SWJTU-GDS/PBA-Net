
# Demo Code for Paper:
# [Title]  - "Learning Palmprint and Behavioral Representations for Robust Dynamic Hand Gesture Authentication"
# [Author] - Xinlu Wang, Xiaorong Gao, Xilai Wang, Zhixue Wang, Wenxiong Kang, Jinlong Li, and Wenwei Song

import torch
import torch.nn as nn
import torch.nn.functional as F
from .featureExtractor import FeatureExtractor


class Model_PBANet(torch.nn.Module):
    def __init__(self, frame_length, group_size, feature_dim):
        super(Model_PBANet, self).__init__()

        self.feature_dim = feature_dim
        self.frame_length = frame_length
        self.block_length = group_size
        self.frames_block = frame_length // group_size

        if group_size != 4 or frame_length % group_size != 0:
            raise ValueError("Each group must contain four frames.")

        # MIEMap construction
        self.shallow_conv = nn.Conv2d(3, 8, kernel_size=7, stride=1, padding=3)
        self.pa_weight = nn.Parameter(torch.tensor(0.5))

        # Behavioral and palmprint branches
        self.behavior_model = FeatureExtractor(feature_dim)
        self.palm_model = FeatureExtractor(feature_dim)

        # Adaptive fusion module
        self.weight_conv = nn.Linear(in_features=feature_dim * 2, out_features=2)
        nn.init.constant_(self.weight_conv.weight, 0)
        nn.init.constant_(self.weight_conv.bias, 0)

    # Construct the Motion Intensity-Enhanced Map (MIEMap)
    def getBehaviorFeature(self, physical_feature):

        x = physical_feature.reshape((-1, self.block_length) + physical_feature.shape[-3:])
        orig_shape = x.shape

        raw_appearance = torch.sum(x, dim=2)
        base_appearance = raw_appearance[:, :self.block_length - 1, :, :]

        x_in = x.reshape(-1, 3, orig_shape[-2], orig_shape[-1])
        x_out = self.shallow_conv(x_in)
        x_out = x_out.reshape(-1, self.block_length, 8, orig_shape[-2], orig_shape[-1])

        pa_diff = x_out[:, :self.block_length - 1, :, :, :] - x_out[:, 1:self.block_length, :, :, :]
        pa_map = torch.sqrt(torch.sum(pa_diff ** 2, dim=2) + 1e-12)

        residual_pa = base_appearance + self.pa_weight * pa_map

        return residual_pa

    # Palmprint feature extraction and temporal aggregation
    def extract_palm_features(self, palm_images, palm_mask=None):

        B, T = palm_images.shape[0], palm_images.shape[1]

        x = self.palm_model(palm_images)
        x = x.reshape(B, T, -1)

        if palm_mask is None:
            return x.mean(dim=1)

        m = palm_mask.unsqueeze(-1).float()
        denom = m.sum(dim=1).clamp(min=1.0)

        return (x * m).sum(dim=1) / denom

    def forward(self, data_frames, palm_images, palm_mask=None):

        B = data_frames.size(0)

        if data_frames.ndim != 5 or data_frames.shape[1:3] != (self.frame_length, 3):
            raise ValueError("Invalid gesture video shape.")

        if palm_images.ndim != 5 or palm_images.shape[0] != B or palm_images.shape[2] != 3:
            raise ValueError("Invalid palmprint ROI shape.")

        if palm_mask is not None and palm_mask.shape != palm_images.shape[:2]:
            raise ValueError("Invalid palmprint mask shape.")

        # Behavioral representation extraction
        cv_input = self.getBehaviorFeature(data_frames)
        cv_feature_raw = self.behavior_model(cv_input)
        cv_feature = cv_feature_raw.reshape(B, self.frames_block, -1).mean(dim=1)
        cv_norm = F.normalize(cv_feature, p=2, dim=1)

        # Palmprint representation extraction
        palm_feat = self.extract_palm_features(palm_images, palm_mask)
        palm_norm = F.normalize(palm_feat, p=2, dim=1)

        # Adaptive feature fusion
        weight_input = torch.cat((cv_feature, palm_feat), dim=1).detach()
        weight_logits = self.weight_conv(weight_input)
        weight_soft = F.softmax(weight_logits, dim=-1)
        weight_sqrt = weight_soft.sqrt()

        cv_weighted = cv_norm.detach() * weight_sqrt[:, :1]
        palm_weighted = palm_norm.detach() * weight_sqrt[:, 1:]
        fused_feature = torch.cat((cv_weighted, palm_weighted), dim=1)

        return {"cv_feature": fused_feature}
