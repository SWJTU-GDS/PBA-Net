# PBA-Net: Palmprint-Behavior Analysis Network

PyTorch implementation of paper:

> **Learning Palmprint and Behavioral Representations for Robust Dynamic Hand Gesture Authentication**
>
> Xinlu Wang<sup>†</sup>, Xiaorong Gao<sup>†</sup>, Xilai Wang, Zhixue Wang, Wenxiong Kang, Jinlong Li, and Wenwei Song<sup>*</sup>.

<sup>†</sup> Equal contribution.  
<sup>*</sup> Corresponding author.

## Main Contribution

Dynamic hand gesture authentication (DHGA) has emerged as a promising contactless biometric technique. The crux of DHGA lies in effectively capturing fine-grained physiological and behavioral characteristics. However, existing methods predominantly focus on enhancing behavioral modeling, while the potential of physiological characteristics, particularly palmprints, remains underexplored in DHGA. Significant pose variations across sessions make consistent palmprint extraction challenging. Moreover, existing behavioral pseudo-modalities still struggle to achieve a favorable trade-off between equal error rate and computational efficiency. To address these limitations, we propose a novel Palmprint-Behavior Analysis Network (PBA-Net). For physiological representation learning, considering the modeling requirements of palmprint characteristics, we design a palmprint ROI tailoring strategy to improve spatial consistency across frames, thereby facilitating fine-grained physiological modeling. For behavioral representation learning, to efficiently capture fine-grained inter-frame cues, we design a lightweight behavioral pseudo-modality, Motion Intensity Enhanced Map, to highlight subtle motions while preserving identity-relevant spatial information. Finally, an adaptive fusion module integrates the complementary representations from the two streams. Extensive experiments on the SCUT-DHGA dataset demonstrate PBA-Net’s effectiveness and state-of-the-art performance, while cross-dataset evaluations from SCUT-DHGA-br to SCUT-RealDHGA confirm its robustness in real-world conditions.

![Overall architecture of PBA-Net](img/PBA-Net.png)


## Comparisons with State-of-the-Art Methods

Comparison of PBA-Net with 19 representative video understanding models on the SCUT-DHGA dataset in terms of authentication performance (EER) and efficiency (Params and FLOPs) under the MG, UMG, and RMG protocols. Among them, the seven methods marked with "*" are specifically designed for DHGA.

| Categories | Networks | Params (M) | MG FLOPs (G)/Video | MG EER (%) | UMG EER (%) | RMG EER (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 2D CNNs | ResNet [40] | 11.5124 | 232.64 | 9.004 | 9.178 | 13.240 |
| | TSN [41] | 11.5124 | 232.64 | 1.437 | 1.756 | 7.113 |
| | TSM [42] | 11.5124 | 232.64 | 1.500 | 2.267 | 8.405 |
| | LRCN [43] | 13.6136 | 232.91 | 4.037 | 4.313 | 10.731 |
| | GRU-RCN [44] | 31.1036 | 673.15 | 4.211 | 4.685 | 11.761 |
| | DwTNL-Net\* [8] | 11.6444 | 59.05 | 0.689 | 0.837 | 8.111 |
| | FSTA-Net\* [15] | 11.6444 | 114.70 | 0.678 | 1.052 | 9.614 |
| 3D CNNs | ResNet-3D [45] | 33.5398 | 752.64 | 2.867 | 3.678 | 14.660 |
| | ResNet-I3D [6], [46] | 33.5021 | 691.98 | 2.511 | 2.659 | 10.585 |
| | R(2+1)D [47] | 33.4289 | 691.68 | 5.530 | 5.930 | 15.165 |
| Symbiotic CNNs | TDS-Net\* [14] | 13.7995 | 239.32 | 1.374 | 1.707 | 6.914 |
| | 3DTDS-Net\* [13] | 11.6774 | 233.36 | 1.363 | 1.482 | 6.221 |
| TS CNNs | Flow1+TSN [48] | 23.0248 | 465.28 | 1.200 | 1.459 | 6.354 |
| | Flow2+TSN [19] | 23.0248 | 465.28 | 1.069 | 1.278 | 5.860 |
| | PAN [20] | 23.0260 | 298.42 | 0.860 | 1.300 | 6.997 |
| | GaitSet [49] | 22.9420 | 236.07 | 1.578 | 1.789 | 7.079 |
| | PB-Net\* [10] | 22.9844 | 171.24 | 0.448 | 0.537 | 5.563 |
| | CMLG-Net\* [16] | 27.2302 | 585.06 | 0.568 | 0.497 | 4.848 |
| | SSAF\* [21] | 11.9414 | 233.71 | 0.188 | 0.329 | 2.271 |
| | **Ours** | 22.8816 | 124.28 | **0.078** | **0.111** | **0.966** |


\* denotes methods specifically designed for DHGA. Reference numbers follow the manuscript.

## Dependencies

- [Python](https://www.python.org/) 3.9
- [PyTorch](https://pytorch.org/) 2.8.0
- [Torchvision](https://github.com/pytorch/vision) 0.23.0
- [NumPy](https://numpy.org/) 1.23.1
- [OpenCV](https://opencv.org/) 4.11.0
- [MediaPipe](https://github.com/google-ai-edge/mediapipe) 0.10.21

The above versions are recommended.

## How to Use

Run [main.py](main.py) for a feedforward demo of PBA-Net:

```bash
python main.py
```

The demo takes randomly generated dynamic hand gesture videos and preprocessed palmprint ROI tensors as inputs and outputs 1024-dimensional fused identity features. It illustrates the network architecture and forward pass, rather than reproducing the reported EER results.

For palmprint ROI preprocessing, first select full-palm frames and then extract normalized palmprint ROIs:

```bash
python preprocess/full_palm.py ./demo/gesture ./demo/full_palm
python preprocess/ROI.py ./demo/full_palm ./demo/ROI
```

The preprocessing scripts and the feedforward demo are independent. Preparing real model inputs requires selecting the first 16 valid ROIs in temporal order, repeating the last valid ROI if fewer than 16 are available, and resizing the images to 224 × 224. The complete training and evaluation pipeline is not included in this repository.

## Contact

\*Corresponding author: Wenwei Song (songwenwei@swjtu.edu.cn).
