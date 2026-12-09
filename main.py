# Demo Code for Paper:
# [Title]  - "Learning Palmprint and Behavioral Representations for Robust Dynamic Hand Gesture Authentication"
# [Author] - Xinlu Wang, Xiaorong Gao, Xilai Wang, Zhixue Wang, Wenxiong Kang, Jinlong Li, and Wenwei Song

import torch
from model.PBANet import Model_PBANet


def feedforward_demo(frame_length, group_size, palm_frames, feature_dim):

    model = Model_PBANet(
        frame_length=frame_length,
        group_size=group_size,
        feature_dim=feature_dim
    )

    model.eval()

    # Dynamic hand gesture videos
    data_frames = torch.randn(2, frame_length, 3, 224, 224)

    # Preprocessed palmprint ROI sequences
    palm_images = torch.randn(2, palm_frames, 3, 224, 224)

    # Feedforward
    with torch.no_grad():
        id_feature = model(data_frames, palm_images)["cv_feature"]

    return id_feature


if __name__ == '__main__':

    # Number of frames in each dynamic hand gesture video
    frame_length = 64

    # Number of frames in each temporal segment
    group_size = 4

    # Number of selected palmprint ROI frames
    palm_frames = 16

    # Identity feature dimension of each branch
    feature_dim = 512

    # Feedforward process
    id_feature = feedforward_demo(
        frame_length, group_size, palm_frames, feature_dim
    )

    print("Identity feature shape:", id_feature.shape)
    print("Demo is finished!")