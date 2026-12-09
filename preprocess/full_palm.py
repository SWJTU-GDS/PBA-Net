# Demo Code for Paper:
# [Title]  - "Learning Palmprint and Behavioral Representations for Robust Dynamic Hand Gesture Authentication"
# [Author] - Xinlu Wang, Xiaorong Gao, Xilai Wang, Zhixue Wang, Wenxiong Kang, Jinlong Li, and Wenwei Song

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp

mp_hands = mp.solutions.hands


# Hand landmark representation
def analyze_hand_landmarks(hand_landmarks, image_width, image_height):
    landmarks_info = {}

    required_landmarks = [
        mp_hands.HandLandmark.WRIST,

        mp_hands.HandLandmark.THUMB_CMC,
        mp_hands.HandLandmark.THUMB_IP,
        mp_hands.HandLandmark.THUMB_TIP,

        mp_hands.HandLandmark.INDEX_FINGER_MCP,
        mp_hands.HandLandmark.INDEX_FINGER_PIP,
        mp_hands.HandLandmark.INDEX_FINGER_DIP,
        mp_hands.HandLandmark.INDEX_FINGER_TIP,

        mp_hands.HandLandmark.MIDDLE_FINGER_MCP,
        mp_hands.HandLandmark.MIDDLE_FINGER_PIP,
        mp_hands.HandLandmark.MIDDLE_FINGER_DIP,
        mp_hands.HandLandmark.MIDDLE_FINGER_TIP,

        mp_hands.HandLandmark.RING_FINGER_MCP,
        mp_hands.HandLandmark.RING_FINGER_PIP,
        mp_hands.HandLandmark.RING_FINGER_DIP,
        mp_hands.HandLandmark.RING_FINGER_TIP,

        mp_hands.HandLandmark.PINKY_MCP,
        mp_hands.HandLandmark.PINKY_PIP,
        mp_hands.HandLandmark.PINKY_DIP,
        mp_hands.HandLandmark.PINKY_TIP,
    ]

    for idx in required_landmarks:
        lm = hand_landmarks.landmark[idx]
        x = float(lm.x * image_width)
        y = float(lm.y * image_height)
        landmarks_info[idx] = {
            "x": x, "y": y,
            "norm_x": lm.x, "norm_y": lm.y, "norm_z": lm.z
        }
    return landmarks_info


# Palm occlusion and finger pose checks
def is_palm_occluded_by_fingers(landmarks_info,
                                expand_ratio=0.02,
                                z_margin=0.02,
                                samples=6):
    palm_pts = [
        (landmarks_info[mp_hands.HandLandmark.WRIST]["x"],
         landmarks_info[mp_hands.HandLandmark.WRIST]["y"]),

        (landmarks_info[mp_hands.HandLandmark.THUMB_CMC]["x"],
         landmarks_info[mp_hands.HandLandmark.THUMB_CMC]["y"]),

        (landmarks_info[mp_hands.HandLandmark.INDEX_FINGER_MCP]["x"],
         landmarks_info[mp_hands.HandLandmark.INDEX_FINGER_MCP]["y"]),

        (landmarks_info[mp_hands.HandLandmark.PINKY_MCP]["x"],
         landmarks_info[mp_hands.HandLandmark.PINKY_MCP]["y"]),
    ]
    palm_pts_np = np.array(palm_pts, dtype=np.float32)
    hull = cv2.convexHull(palm_pts_np)

    hull_xy = hull.reshape(-1, 2)
    cx, cy = hull_xy[:, 0].mean(), hull_xy[:, 1].mean()
    hull_xy_exp = np.stack([
        cx + (hull_xy[:, 0] - cx) * (1.0 + expand_ratio),
        cy + (hull_xy[:, 1] - cy) * (1.0 + expand_ratio),
    ], axis=1).astype(np.float32)
    hull_exp = hull_xy_exp.reshape(-1, 1, 2)

    def point_in_hull(px, py):
        return cv2.pointPolygonTest(hull_exp, (float(px), float(py)), False) >= 0

    z_refs = [
        landmarks_info[mp_hands.HandLandmark.WRIST]["norm_z"],
        landmarks_info[mp_hands.HandLandmark.INDEX_FINGER_MCP]["norm_z"],
        landmarks_info[mp_hands.HandLandmark.MIDDLE_FINGER_MCP]["norm_z"],
        landmarks_info[mp_hands.HandLandmark.RING_FINGER_MCP]["norm_z"],
        landmarks_info[mp_hands.HandLandmark.PINKY_MCP]["norm_z"],
    ]
    palm_z = float(np.mean(z_refs))

    def finger_in_front(p):

        return p["norm_z"] < (palm_z - z_margin)

    check_points = [
        mp_hands.HandLandmark.INDEX_FINGER_DIP, mp_hands.HandLandmark.INDEX_FINGER_TIP,
        mp_hands.HandLandmark.MIDDLE_FINGER_DIP, mp_hands.HandLandmark.MIDDLE_FINGER_TIP,
        mp_hands.HandLandmark.RING_FINGER_DIP, mp_hands.HandLandmark.RING_FINGER_TIP,
        mp_hands.HandLandmark.PINKY_DIP, mp_hands.HandLandmark.PINKY_TIP,
    ]

    for idx in check_points:
        p = landmarks_info[idx]
        if point_in_hull(p["x"], p["y"]) and finger_in_front(p):
            return True

    finger_segments = [
        (mp_hands.HandLandmark.INDEX_FINGER_DIP, mp_hands.HandLandmark.INDEX_FINGER_TIP),
        (mp_hands.HandLandmark.MIDDLE_FINGER_DIP, mp_hands.HandLandmark.MIDDLE_FINGER_TIP),
        (mp_hands.HandLandmark.RING_FINGER_DIP, mp_hands.HandLandmark.RING_FINGER_TIP),
        (mp_hands.HandLandmark.PINKY_DIP, mp_hands.HandLandmark.PINKY_TIP),
    ]

    for a_i, b_i in finger_segments:
        a = landmarks_info[a_i]
        b = landmarks_info[b_i]

        for t in np.linspace(0, 1, samples):
            x = a["x"] * (1 - t) + b["x"] * t
            y = a["y"] * (1 - t) + b["y"] * t
            z = a["norm_z"] * (1 - t) + b["norm_z"] * t
            if point_in_hull(x, y) and (z < palm_z - z_margin):
                return True

    return False


def is_palm_occluded_by_thumb(landmarks_info,
                              expand_ratio=0.02,
                              z_margin=0.01,
                              samples=8,
                              center_dist_ratio=0.55):
    palm_pts = [
        (landmarks_info[mp_hands.HandLandmark.WRIST]["x"],
         landmarks_info[mp_hands.HandLandmark.WRIST]["y"]),
        (landmarks_info[mp_hands.HandLandmark.THUMB_CMC]["x"],
         landmarks_info[mp_hands.HandLandmark.THUMB_CMC]["y"]),
        (landmarks_info[mp_hands.HandLandmark.INDEX_FINGER_MCP]["x"],
         landmarks_info[mp_hands.HandLandmark.INDEX_FINGER_MCP]["y"]),
        (landmarks_info[mp_hands.HandLandmark.PINKY_MCP]["x"],
         landmarks_info[mp_hands.HandLandmark.PINKY_MCP]["y"]),
    ]
    palm_pts_np = np.array(palm_pts, dtype=np.float32)
    hull = cv2.convexHull(palm_pts_np)

    hull_xy = hull.reshape(-1, 2)
    cx2d, cy2d = hull_xy[:, 0].mean(), hull_xy[:, 1].mean()
    hull_xy_exp = np.stack([
        cx2d + (hull_xy[:, 0] - cx2d) * (1.0 + expand_ratio),
        cy2d + (hull_xy[:, 1] - cy2d) * (1.0 + expand_ratio),
    ], axis=1).astype(np.float32)
    hull_exp = hull_xy_exp.reshape(-1, 1, 2)

    def point_in_hull(px, py):
        return cv2.pointPolygonTest(hull_exp, (float(px), float(py)), False) >= 0

    z_refs = [
        landmarks_info[mp_hands.HandLandmark.WRIST]["norm_z"],
        landmarks_info[mp_hands.HandLandmark.INDEX_FINGER_MCP]["norm_z"],
        landmarks_info[mp_hands.HandLandmark.MIDDLE_FINGER_MCP]["norm_z"],
        landmarks_info[mp_hands.HandLandmark.RING_FINGER_MCP]["norm_z"],
        landmarks_info[mp_hands.HandLandmark.PINKY_MCP]["norm_z"],
    ]
    palm_z = float(np.mean(z_refs))

    def in_front(z):

        return z < (palm_z - z_margin)

    wrist = landmarks_info[mp_hands.HandLandmark.WRIST]
    index_mcp  = landmarks_info[mp_hands.HandLandmark.INDEX_FINGER_MCP]
    middle_mcp = landmarks_info[mp_hands.HandLandmark.MIDDLE_FINGER_MCP]
    ring_mcp   = landmarks_info[mp_hands.HandLandmark.RING_FINGER_MCP]
    pinky_mcp  = landmarks_info[mp_hands.HandLandmark.PINKY_MCP]
    palm_center = {
        "norm_x": (wrist["norm_x"] + index_mcp["norm_x"] + middle_mcp["norm_x"] + ring_mcp["norm_x"] + pinky_mcp["norm_x"]) / 5.0,
        "norm_y": (wrist["norm_y"] + index_mcp["norm_y"] + middle_mcp["norm_y"] + ring_mcp["norm_y"] + pinky_mcp["norm_y"]) / 5.0,
        "norm_z": (wrist["norm_z"] + index_mcp["norm_z"] + middle_mcp["norm_z"] + ring_mcp["norm_z"] + pinky_mcp["norm_z"]) / 5.0,
    }

    pw = palm_scale_3d(landmarks_info)
    if pw < 1e-6:
        return False

    thumb_ip  = landmarks_info[mp_hands.HandLandmark.THUMB_IP]
    thumb_tip = landmarks_info[mp_hands.HandLandmark.THUMB_TIP]

    for p in [thumb_ip, thumb_tip]:
        if point_in_hull(p["x"], p["y"]):

            center_d = dist3d_norm(p, palm_center) / pw
            if center_d < center_dist_ratio:

                if in_front(p["norm_z"]) or z_margin <= 0.0:
                    return True

                return True

    a, b = thumb_ip, thumb_tip
    for t in np.linspace(0, 1, samples):
        x = a["x"] * (1 - t) + b["x"] * t
        y = a["y"] * (1 - t) + b["y"] * t
        z = a["norm_z"] * (1 - t) + b["norm_z"] * t
        if point_in_hull(x, y):
            if in_front(z) or z_margin <= 0.0:
                return True
            return True

    return False


def is_thumb_pinching_other_fingers(landmarks_info,
                                    tip_tip_ratio_th=0.18,
                                    tip_joint_ratio_th=0.14):
    pw = palm_scale_3d(landmarks_info)
    if pw < 1e-6:
        return False

    thumb_tip = landmarks_info[mp_hands.HandLandmark.THUMB_TIP]
    thumb_ip  = landmarks_info[mp_hands.HandLandmark.THUMB_IP]

    finger_tips = [
        landmarks_info[mp_hands.HandLandmark.INDEX_FINGER_TIP],
        landmarks_info[mp_hands.HandLandmark.MIDDLE_FINGER_TIP],
        landmarks_info[mp_hands.HandLandmark.RING_FINGER_TIP],
        landmarks_info[mp_hands.HandLandmark.PINKY_TIP],
    ]
    for ft in finger_tips:
        d = dist3d_norm(thumb_tip, ft) / pw
        if d < tip_tip_ratio_th:
            return True

    finger_joints = [
        landmarks_info[mp_hands.HandLandmark.INDEX_FINGER_DIP],
        landmarks_info[mp_hands.HandLandmark.INDEX_FINGER_PIP],
        landmarks_info[mp_hands.HandLandmark.MIDDLE_FINGER_DIP],
        landmarks_info[mp_hands.HandLandmark.MIDDLE_FINGER_PIP],
        landmarks_info[mp_hands.HandLandmark.RING_FINGER_DIP],
        landmarks_info[mp_hands.HandLandmark.RING_FINGER_PIP],
        landmarks_info[mp_hands.HandLandmark.PINKY_DIP],
        landmarks_info[mp_hands.HandLandmark.PINKY_PIP],
    ]

    for fj in finger_joints:
        d1 = dist3d_norm(thumb_tip, fj) / pw
        d2 = dist3d_norm(thumb_ip,  fj) / pw
        if d1 < tip_joint_ratio_th or d2 < tip_joint_ratio_th:
            return True

    return False


def is_fingers_curled_toward_palm_center(landmarks_info,
                                         pip_center_ratio_th=0.38,
                                         min_bad_fingers=2):
    pw = palm_scale_3d(landmarks_info)
    if pw < 1e-6:
        return False

    wrist = landmarks_info[mp_hands.HandLandmark.WRIST]
    index_mcp  = landmarks_info[mp_hands.HandLandmark.INDEX_FINGER_MCP]
    middle_mcp = landmarks_info[mp_hands.HandLandmark.MIDDLE_FINGER_MCP]
    ring_mcp   = landmarks_info[mp_hands.HandLandmark.RING_FINGER_MCP]
    pinky_mcp  = landmarks_info[mp_hands.HandLandmark.PINKY_MCP]

    palm_center = {
        "norm_x": (wrist["norm_x"] + index_mcp["norm_x"] + middle_mcp["norm_x"] + ring_mcp["norm_x"] + pinky_mcp["norm_x"]) / 5.0,
        "norm_y": (wrist["norm_y"] + index_mcp["norm_y"] + middle_mcp["norm_y"] + ring_mcp["norm_y"] + pinky_mcp["norm_y"]) / 5.0,
        "norm_z": (wrist["norm_z"] + index_mcp["norm_z"] + middle_mcp["norm_z"] + ring_mcp["norm_z"] + pinky_mcp["norm_z"]) / 5.0,
    }

    pip_ids = [
        mp_hands.HandLandmark.INDEX_FINGER_PIP,
        mp_hands.HandLandmark.MIDDLE_FINGER_PIP,
        mp_hands.HandLandmark.RING_FINGER_PIP,
        mp_hands.HandLandmark.PINKY_PIP,
    ]

    bad = 0
    for pid in pip_ids:
        d = dist3d_norm(landmarks_info[pid], palm_center) / pw
        if d < pip_center_ratio_th:
            bad += 1

    return bad >= min_bad_fingers


# Geometric measurements
def dist2d_px(a, b):
    return math.sqrt((a["x"] - b["x"])**2 + (a["y"] - b["y"])**2)


def dist3d_norm(a, b):
    return math.sqrt((a["norm_x"] - b["norm_x"])**2 +
                     (a["norm_y"] - b["norm_y"])**2 +
                     (a["norm_z"] - b["norm_z"])**2)


def angle_3d(a, b, c):
    bax = a["norm_x"] - b["norm_x"]
    bay = a["norm_y"] - b["norm_y"]
    baz = a["norm_z"] - b["norm_z"]
    bcx = c["norm_x"] - b["norm_x"]
    bcy = c["norm_y"] - b["norm_y"]
    bcz = c["norm_z"] - b["norm_z"]

    dot = bax*bcx + bay*bcy + baz*bcz
    lab = math.sqrt(bax*bax + bay*bay + baz*baz)
    lbc = math.sqrt(bcx*bcx + bcy*bcy + bcz*bcz)
    if lab < 1e-6 or lbc < 1e-6:
        return 0.0
    cosv = dot / (lab * lbc)
    cosv = max(min(cosv, 1.0), -1.0)
    return math.degrees(math.acos(cosv))


def palm_scale_3d(landmarks_info):
    thumb_cmc = landmarks_info[mp_hands.HandLandmark.THUMB_CMC]
    pinky_mcp = landmarks_info[mp_hands.HandLandmark.PINKY_MCP]
    pw = dist3d_norm(thumb_cmc, pinky_mcp)
    return pw


# Full-palm geometric rules
def is_palm_complete(landmarks_info, image_width, image_height,
                     min_palm_px_ratio=0.06):
    wrist     = landmarks_info[mp_hands.HandLandmark.WRIST]
    thumb_cmc = landmarks_info[mp_hands.HandLandmark.THUMB_CMC]
    pinky_mcp = landmarks_info[mp_hands.HandLandmark.PINKY_MCP]

    palm_w_px = dist2d_px(thumb_cmc, pinky_mcp)

    min_palm_size = min(image_width, image_height) * min_palm_px_ratio
    if palm_w_px < min_palm_size:
        return False

    wrist_to_palm = dist2d_px(wrist, thumb_cmc)
    if wrist_to_palm < 0.3 * palm_w_px:
        return False

    return True


def is_fingers_extended(landmarks_info, angle_thresh_deg=130, min_extended=4):
    fingers = [
        (mp_hands.HandLandmark.INDEX_FINGER_MCP,
         mp_hands.HandLandmark.INDEX_FINGER_PIP,
         mp_hands.HandLandmark.INDEX_FINGER_TIP),

        (mp_hands.HandLandmark.MIDDLE_FINGER_MCP,
         mp_hands.HandLandmark.MIDDLE_FINGER_PIP,
         mp_hands.HandLandmark.MIDDLE_FINGER_TIP),

        (mp_hands.HandLandmark.RING_FINGER_MCP,
         mp_hands.HandLandmark.RING_FINGER_PIP,
         mp_hands.HandLandmark.RING_FINGER_TIP),

        (mp_hands.HandLandmark.PINKY_MCP,
         mp_hands.HandLandmark.PINKY_PIP,
         mp_hands.HandLandmark.PINKY_TIP),
    ]

    extended = 0
    for mcp_i, pip_i, tip_i in fingers:
        ang = angle_3d(landmarks_info[mcp_i], landmarks_info[pip_i], landmarks_info[tip_i])
        if ang >= angle_thresh_deg:
            extended += 1

    return extended >= min_extended


def is_thumb_folded(landmarks_info, angle_thresh_deg=150):
    cmc = landmarks_info[mp_hands.HandLandmark.THUMB_CMC]
    ip  = landmarks_info[mp_hands.HandLandmark.THUMB_IP]
    tip = landmarks_info[mp_hands.HandLandmark.THUMB_TIP]
    ang = angle_3d(cmc, ip, tip)
    return ang < angle_thresh_deg


def is_thumb_sufficiently_open(landmarks_info,
                               tip_to_index_ratio_th=0.22,
                               ip_to_index_ratio_th=0.14,
                               angle_deg_th=15.0):
    wrist = landmarks_info[mp_hands.HandLandmark.WRIST]
    thumb_tip = landmarks_info[mp_hands.HandLandmark.THUMB_TIP]
    thumb_ip  = landmarks_info[mp_hands.HandLandmark.THUMB_IP]
    index_mcp = landmarks_info[mp_hands.HandLandmark.INDEX_FINGER_MCP]

    pw = palm_scale_3d(landmarks_info)
    if pw < 1e-6:
        return False

    tip_to_index = dist3d_norm(thumb_tip, index_mcp) / pw
    ip_to_index  = dist3d_norm(thumb_ip,  index_mcp) / pw

    if tip_to_index < tip_to_index_ratio_th:
        return False
    if ip_to_index < ip_to_index_ratio_th:
        return False

    vec_a = (
        index_mcp["norm_x"] - wrist["norm_x"],
        index_mcp["norm_y"] - wrist["norm_y"],
        index_mcp["norm_z"] - wrist["norm_z"],
    )
    vec_b = (
        thumb_tip["norm_x"] - wrist["norm_x"],
        thumb_tip["norm_y"] - wrist["norm_y"],
        thumb_tip["norm_z"] - wrist["norm_z"],
    )
    la = math.sqrt(vec_a[0]**2 + vec_a[1]**2 + vec_a[2]**2)
    lb = math.sqrt(vec_b[0]**2 + vec_b[1]**2 + vec_b[2]**2)
    if la < 1e-6 or lb < 1e-6:
        return False
    cosang = (vec_a[0]*vec_b[0] + vec_a[1]*vec_b[1] + vec_a[2]*vec_b[2]) / (la*lb)
    cosang = max(min(cosang, 1.0), -1.0)
    ang = math.degrees(math.acos(cosang))

    if ang < angle_deg_th:
        return False

    return True


def is_middle_pinky_drooping_below_index_mid(landmarks_info, image_width, image_height,
                                             margin_ratio=0.05, require_both=True):
    idx_pip = landmarks_info[mp_hands.HandLandmark.INDEX_FINGER_PIP]
    mid_tip = landmarks_info[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
    pinky_tip = landmarks_info[mp_hands.HandLandmark.PINKY_TIP]
    wrist = landmarks_info[mp_hands.HandLandmark.WRIST]

    hand_len = math.sqrt(
        ((wrist["norm_x"] - mid_tip["norm_x"]) * image_width) ** 2 +
        ((wrist["norm_y"] - mid_tip["norm_y"]) * image_height) ** 2
    )
    if hand_len <= 1e-6:
        margin_norm = 0.02
    else:
        margin_norm = (margin_ratio * hand_len) / max(image_height, 1)

    mid_low = (mid_tip["norm_y"] - idx_pip["norm_y"]) > margin_norm
    pinky_low = (pinky_tip["norm_y"] - idx_pip["norm_y"]) > margin_norm

    return (mid_low and pinky_low) if require_both else (mid_low or pinky_low)


def is_thumb_index_nearly_colinear(landmarks_info,
                                   angle_thresh_deg=20,
                                   tip_dist_ratio_thresh=0.22):
    thumb_tip = landmarks_info[mp_hands.HandLandmark.THUMB_TIP]
    thumb_ip  = landmarks_info[mp_hands.HandLandmark.THUMB_IP]
    index_mcp = landmarks_info[mp_hands.HandLandmark.INDEX_FINGER_MCP]
    index_tip = landmarks_info[mp_hands.HandLandmark.INDEX_FINGER_TIP]

    pw = palm_scale_3d(landmarks_info)
    if pw < 1e-6:
        return False

    v_index = (
        index_tip["norm_x"] - index_mcp["norm_x"],
        index_tip["norm_y"] - index_mcp["norm_y"],
        index_tip["norm_z"] - index_mcp["norm_z"],
    )
    v_thumb = (
        thumb_tip["norm_x"] - thumb_ip["norm_x"],
        thumb_tip["norm_y"] - thumb_ip["norm_y"],
        thumb_tip["norm_z"] - thumb_ip["norm_z"],
    )

    li = math.sqrt(v_index[0]**2 + v_index[1]**2 + v_index[2]**2)
    lt = math.sqrt(v_thumb[0]**2 + v_thumb[1]**2 + v_thumb[2]**2)
    if li < 1e-6 or lt < 1e-6:
        return False

    dot = v_index[0]*v_thumb[0] + v_index[1]*v_thumb[1] + v_index[2]*v_thumb[2]
    cosang = dot / (li*lt)
    cosang = max(min(cosang, 1.0), -1.0)
    ang = math.degrees(math.acos(cosang))

    tip_to_index = dist3d_norm(thumb_tip, index_mcp) / pw
    return (ang < angle_thresh_deg) and (tip_to_index < tip_dist_ratio_thresh)


def are_four_fingers_long_enough(landmarks_info, min_ratio=0.50):
    pw = palm_scale_3d(landmarks_info)
    if pw < 1e-6:
        return False

    pairs = [
        (mp_hands.HandLandmark.INDEX_FINGER_MCP,  mp_hands.HandLandmark.INDEX_FINGER_TIP),
        (mp_hands.HandLandmark.MIDDLE_FINGER_MCP, mp_hands.HandLandmark.MIDDLE_FINGER_TIP),
        (mp_hands.HandLandmark.RING_FINGER_MCP,   mp_hands.HandLandmark.RING_FINGER_TIP),
        (mp_hands.HandLandmark.PINKY_MCP,         mp_hands.HandLandmark.PINKY_TIP),
    ]

    for mcp_i, tip_i in pairs:
        d = dist3d_norm(landmarks_info[mcp_i], landmarks_info[tip_i])
        if (d / pw) < min_ratio:
            return False
    return True


def is_palm_print_visible(landmarks_info,
                          gap_ratio_th=0.17,
                          require_gaps=3,
                          tip_center_ratio_th=0.55,
                          require_tips=3):
    pw = palm_scale_3d(landmarks_info)
    if pw < 1e-6:
        return False

    tips = [
        landmarks_info[mp_hands.HandLandmark.INDEX_FINGER_TIP],
        landmarks_info[mp_hands.HandLandmark.MIDDLE_FINGER_TIP],
        landmarks_info[mp_hands.HandLandmark.RING_FINGER_TIP],
        landmarks_info[mp_hands.HandLandmark.PINKY_TIP],
    ]
    gaps = [dist3d_norm(tips[i], tips[i+1]) / pw for i in range(3)]
    good_gaps = sum(g >= gap_ratio_th for g in gaps)

    if good_gaps < require_gaps:
        return False

    wrist = landmarks_info[mp_hands.HandLandmark.WRIST]
    index_mcp  = landmarks_info[mp_hands.HandLandmark.INDEX_FINGER_MCP]
    middle_mcp = landmarks_info[mp_hands.HandLandmark.MIDDLE_FINGER_MCP]
    ring_mcp   = landmarks_info[mp_hands.HandLandmark.RING_FINGER_MCP]
    pinky_mcp  = landmarks_info[mp_hands.HandLandmark.PINKY_MCP]

    cx = (wrist["norm_x"] + index_mcp["norm_x"] + middle_mcp["norm_x"] + ring_mcp["norm_x"] + pinky_mcp["norm_x"]) / 5.0
    cy = (wrist["norm_y"] + index_mcp["norm_y"] + middle_mcp["norm_y"] + ring_mcp["norm_y"] + pinky_mcp["norm_y"]) / 5.0
    cz = (wrist["norm_z"] + index_mcp["norm_z"] + middle_mcp["norm_z"] + ring_mcp["norm_z"] + pinky_mcp["norm_z"]) / 5.0

    palm_center = {"norm_x": cx, "norm_y": cy, "norm_z": cz}

    tip_center = [dist3d_norm(t, palm_center) / pw for t in tips]
    good_tips = sum(d >= tip_center_ratio_th for d in tip_center)

    if good_tips < require_tips:
        return False

    return True


def are_fingers_well_spread_strict(landmarks_info, min_gap_ratio=0.22):
    pw = palm_scale_3d(landmarks_info)
    if pw < 1e-6:
        return False

    tips = [
        landmarks_info[mp_hands.HandLandmark.INDEX_FINGER_TIP],
        landmarks_info[mp_hands.HandLandmark.MIDDLE_FINGER_TIP],
        landmarks_info[mp_hands.HandLandmark.RING_FINGER_TIP],
        landmarks_info[mp_hands.HandLandmark.PINKY_TIP],
    ]
    gaps = [dist3d_norm(tips[i], tips[i+1]) / pw for i in range(3)]
    return all(g >= min_gap_ratio for g in gaps)


# Combine all geometric rules
def check_rules(image_bgr, landmarks_info, width, height):
    failed_reasons = []

    if not is_palm_complete(landmarks_info, width, height):
        failed_reasons.append("palm_complete")

    if not is_fingers_extended(landmarks_info, angle_thresh_deg=150, min_extended=4):
        failed_reasons.append("fingers_extended")

    if is_thumb_folded(landmarks_info, angle_thresh_deg=150):
        failed_reasons.append("thumb_folded")

    if is_palm_occluded_by_thumb(landmarks_info, expand_ratio=0.02, z_margin=0.01,
                             samples=8, center_dist_ratio=0.55):
        failed_reasons.append("thumb_occluded_palm")

    if not is_thumb_sufficiently_open(landmarks_info,
                                      tip_to_index_ratio_th=0.22,
                                      ip_to_index_ratio_th=0.14,
                                      angle_deg_th=15.0):
        failed_reasons.append("thumb_not_open")

    if is_middle_pinky_drooping_below_index_mid(landmarks_info, width, height,
                                                margin_ratio=0.05, require_both=True):
        failed_reasons.append("middle_pinky_low")

    if not are_four_fingers_long_enough(landmarks_info, min_ratio=0.45):
        failed_reasons.append("four_fingers_short")

    if not is_palm_print_visible(landmarks_info,
                                 gap_ratio_th=0.17,
                                 require_gaps=3,
                                 tip_center_ratio_th=0.55,
                                 require_tips=3):
        failed_reasons.append("palm_occluded_by_fingers")
    if is_thumb_pinching_other_fingers(landmarks_info,
                                   tip_tip_ratio_th=0.18,
                                   tip_joint_ratio_th=0.14):
        failed_reasons.append("thumb_pinching_fingers")

    if not are_fingers_well_spread_strict(landmarks_info, min_gap_ratio=0.22):
        failed_reasons.append("fingers_not_well_spread")

    if is_thumb_index_nearly_colinear(landmarks_info,
                                      angle_thresh_deg=20,
                                      tip_dist_ratio_thresh=0.22):
        failed_reasons.append("thumb_index_colinear")

    if is_palm_occluded_by_fingers(landmarks_info):
        failed_reasons.append("palm_occluded")
    if is_fingers_curled_toward_palm_center(landmarks_info,
                                        pip_center_ratio_th=0.38,
                                        min_bad_fingers=2):
        failed_reasons.append("fingers_curled_toward_palm")

    return len(failed_reasons) == 0, failed_reasons


# Image enhancement for landmark detection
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

    if not (results and results.multi_hand_landmarks):
        enhanced_img = apply_advanced_clahe(image_rgb)
        results = hands_low_conf.process(enhanced_img)

    if not (results and results.multi_hand_landmarks):
        dimmed_img = cv2.convertScaleAbs(image_rgb, alpha=0.8, beta=-20)
        results = hands_low_conf.process(dimmed_img)

    if not (results and results.multi_hand_landmarks):
        return None

    return results.multi_hand_landmarks[0]


# Select full-palm frames from a single gesture video directory
def select_full_palm_frames(input_folder, output_folder):
    input_folder = Path(input_folder)
    output_folder = Path(output_folder)
    if not input_folder.is_dir():
        raise ValueError("Input folder must be a directory of video frames.")
    if input_folder.resolve() == output_folder.resolve():
        raise ValueError("Use a separate output folder.")
    output_folder.mkdir(parents=True, exist_ok=True)

    image_files = sorted(p for p in input_folder.iterdir()
                         if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    selected_frames = []

    with mp_hands.Hands(static_image_mode=True, max_num_hands=1,
                        min_detection_confidence=0.2) as hands_default, \
         mp_hands.Hands(static_image_mode=True, max_num_hands=1,
                        min_detection_confidence=0.05) as hands_low_conf:

        for image_path in image_files:
            image = cv2.imread(str(image_path))
            if image is None:
                continue

            h, w = image.shape[:2]
            hand_landmarks = detect_hand_landmarks(image, hands_default, hands_low_conf)
            if hand_landmarks is None:
                continue

            landmarks_info = analyze_hand_landmarks(hand_landmarks, w, h)
            ok, _ = check_rules(image, landmarks_info, w, h)

            if ok:
                save_path = output_folder / image_path.name
                if not cv2.imwrite(str(save_path), image):
                    raise OSError(f"Failed to save {save_path}")
                selected_frames.append(save_path)

    return selected_frames


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Full-palm frame selection")
    parser.add_argument("input_folder", help="Directory containing gesture video frames")
    parser.add_argument("output_folder", help="Directory for selected full-palm frames")
    args = parser.parse_args()

    selected_frames = select_full_palm_frames(args.input_folder, args.output_folder)
    print(f"Selected {len(selected_frames)} full-palm frames.")
