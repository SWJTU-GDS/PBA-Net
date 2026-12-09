# Demo Code for Paper:
# [Title]  - "Learning Palmprint and Behavioral Representations for Robust Dynamic Hand Gesture Authentication"
# [Author] - Xinlu Wang, Xiaorong Gao, Xilai Wang, Zhixue Wang, Wenxiong Kang, Jinlong Li, and Wenwei Song

import argparse
import math
from pathlib import Path

import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands


# Image enhancement for overexposed frames
def apply_advanced_clahe(image_rgb):
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l)

    lab_res = cv2.merge((l_clahe, a, b))
    enhanced = cv2.cvtColor(lab_res, cv2.COLOR_LAB2RGB)
    return enhanced


# Landmark detection with the original fallback strategies
def detect_hand_landmarks(image_bgr, hands_default, hands_low_conf):
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    results = hands_default.process(image_rgb)
    if results and results.multi_hand_landmarks:
        return results.multi_hand_landmarks[0]

    enhanced_img = apply_advanced_clahe(image_rgb)
    results = hands_low_conf.process(enhanced_img)
    if results and results.multi_hand_landmarks:
        return results.multi_hand_landmarks[0]

    dimmed_img = cv2.convertScaleAbs(image_rgb, alpha=0.8, beta=-20)
    results = hands_low_conf.process(dimmed_img)
    if results and results.multi_hand_landmarks:
        return results.multi_hand_landmarks[0]

    return None


# Geometry-guided palmprint ROI extraction
def extract_palm_roi(image_path, save_dir, hands_default, hands_low_conf):
    image = cv2.imread(str(image_path))
    if image is None:
        return None

    base_name = Path(image_path).stem
    h, w, _ = image.shape

    hand_landmarks = detect_hand_landmarks(image, hands_default, hands_low_conf)
    if hand_landmarks is None:
        return None

    def lm_xy(idx):
        lm = hand_landmarks.landmark[idx]
        return float(lm.x * w), float(lm.y * h)

    H = mp.solutions.hands.HandLandmark
    WRIST = H.WRIST
    INDEX_MCP = H.INDEX_FINGER_MCP
    MIDDLE_MCP = H.MIDDLE_FINGER_MCP
    RING_MCP = H.RING_FINGER_MCP
    PINKY_MCP = H.PINKY_MCP

    # Estimate palm orientation and scale
    ix_i, iy_i = lm_xy(INDEX_MCP)
    px_i, py_i = lm_xy(PINKY_MCP)

    dx = px_i - ix_i
    dy = py_i - iy_i
    angle = math.degrees(math.atan2(dy, dx))
    distance = int(round(math.hypot(dx, dy)))

    if distance < 5:
        return None

    scale = 1.8
    side = int(round(distance * scale))

    t_center = 0.40
    down_shift = -0.20
    left_extra_ratio = 0.20

    # Reference point and affine rotation
    wx, wy = lm_xy(WRIST)
    ix, iy = lm_xy(INDEX_MCP)
    mx, my = lm_xy(MIDDLE_MCP)
    rx, ry = lm_xy(RING_MCP)
    px, py = lm_xy(PINKY_MCP)

    mcp_cx = (ix + mx + rx + px) / 4.0
    mcp_cy = (iy + my + ry + py) / 4.0

    rot_cx = wx + t_center * (mcp_cx - wx)
    rot_cy = wy + t_center * (mcp_cy - wy)
    rot_center = (rot_cx, rot_cy)

    rot_mat = cv2.getRotationMatrix2D(rot_center, angle, 1.0)
    rotated = cv2.warpAffine(image, rot_mat, (w, h))

    # Geometry-guided crop center
    vx = (mcp_cx - wx)
    vy = (mcp_cy - wy)
    vlen = math.hypot(vx, vy) + 1e-6
    ux, uy = vx / vlen, vy / vlen

    wx2, wy2 = uy, -ux

    shift_long = distance * down_shift
    shift_wide = distance * left_extra_ratio

    cx = rot_center[0] - ux * shift_long + wx2 * shift_wide
    cy = rot_center[1] - uy * shift_long + wy2 * shift_wide

    cx_i, cy_i = int(round(cx)), int(round(cy))
    x1 = cx_i - side // 2
    y1 = cy_i - side // 2
    x2 = x1 + side
    y2 = y1 + side

    # Boundary padding and ROI cropping
    left = max(0, -x1)
    top = max(0, -y1)
    right = max(0, x2 - w)
    bottom = max(0, y2 - h)

    if left or top or right or bottom:
        rotated = cv2.copyMakeBorder(
            rotated, top, bottom, left, right, cv2.BORDER_REPLICATE
        )
        x1 += left
        x2 += left
        y1 += top
        y2 += top

    palm_roi = rotated[y1:y2, x1:x2]
    if palm_roi.size == 0:
        return None

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / f"{base_name}_roi.jpg"
    if not cv2.imwrite(str(save_path), palm_roi):
        raise OSError(f"Failed to save {save_path}")
    return palm_roi


# Extract palmprint ROIs from a single directory of selected full-palm frames
def extract_palm_rois(input_folder, output_folder):
    input_folder = Path(input_folder)
    output_folder = Path(output_folder)
    if not input_folder.is_dir():
        raise ValueError("Input folder must be a directory of full-palm frames.")
    if input_folder.resolve() == output_folder.resolve():
        raise ValueError("Use a separate output folder.")
    output_folder.mkdir(parents=True, exist_ok=True)

    image_files = sorted(p for p in input_folder.iterdir()
                         if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    saved_rois = []

    with mp_hands.Hands(static_image_mode=True, max_num_hands=1,
                        min_detection_confidence=0.2) as hands_default, \
         mp_hands.Hands(static_image_mode=True, max_num_hands=1,
                        min_detection_confidence=0.05) as hands_low_conf:

        for image_path in image_files:
            palm_roi = extract_palm_roi(image_path, output_folder,
                                        hands_default, hands_low_conf)
            if palm_roi is not None:
                saved_rois.append(output_folder / f"{image_path.stem}_roi.jpg")

    return saved_rois


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Palmprint ROI extraction")
    parser.add_argument("input_folder", help="Directory containing selected full-palm frames")
    parser.add_argument("output_folder", help="Directory for extracted palmprint ROIs")
    args = parser.parse_args()

    saved_rois = extract_palm_rois(args.input_folder, args.output_folder)
    print(f"Extracted {len(saved_rois)} palmprint ROIs.")
