import numpy as np
import cv2
from typing import Dict, Any, Tuple, Optional


# Palette for 11 anatomical foot bones (Distinct, medical-grade color palette)
BONE_COLORS = {
    "Calcaneus": (230, 80, 50),       # Deep Blue / Cyan-accent
    "Cuboid": (60, 180, 75),          # Green
    "Fibula": (245, 130, 49),         # Orange
    "Lateral Cuneiform": (145, 30, 180), # Purple
    "Medial Cuneiform": (70, 240, 240),  # Cyan
    "Metatarsal 1": (240, 50, 230),   # Magenta
    "Metatarsal 5": (210, 245, 60),   # Lime
    "Navicular": (250, 190, 190),     # Coral / Pink
    "Phalanges": (0, 128, 128),       # Teal
    "Talus": (255, 225, 25),          # Gold / Yellow
    "Tibia": (0, 130, 200)            # Sky Blue
}


def draw_diagnostic_overlay(
    image: np.ndarray,
    masks: Dict[str, np.ndarray],
    results: Dict[str, Any],
    alpha: float = 0.45
) -> np.ndarray:
    """
    Renders bone segmentation masks, clinical measurement lines, and diagnostic summary cards
    directly onto the foot radiograph.
    """
    img = image.copy()
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    h, w = img.shape[:2]
    overlay = img.copy()

    # 1. Render Translucent Bone Segmentations & Contours
    for bone_name, mask in masks.items():
        if mask is None or np.sum(mask) == 0:
            continue
        color = BONE_COLORS.get(bone_name, (200, 200, 200))
        # BGR for OpenCV
        bgr_color = (int(color[2]), int(color[1]), int(color[0]))

        binary_mask = (mask > 0).astype(np.uint8)
        overlay[binary_mask == 1] = bgr_color

    # Blend overlay with original image
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

    # Draw crisp contour borders
    for bone_name, mask in masks.items():
        if mask is None or np.sum(mask) == 0:
            continue
        color = BONE_COLORS.get(bone_name, (200, 200, 200))
        bgr_color = (int(color[2]), int(color[1]), int(color[0]))
        contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, contours, -1, bgr_color, 2, cv2.LINE_AA)

    # 2. Render Biomechanical Diagnostic Axes
    axes = results.get("axes", {})

    # Plantar Baseline (Ground Horizontal Reference)
    if "plantar_baseline" in axes:
        p_base = axes["plantar_baseline"]
        p1 = (int(p_base["p1"][0]), int(p_base["p1"][1]))
        p2 = (int(p_base["p2"][0]), int(p_base["p2"][1]))
        # Extend line across base
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        ext_p1 = (max(0, p1[0] - int(dx * 0.4)), int(p1[1] - dy * 0.4))
        ext_p2 = (min(w, p2[0] + int(dx * 0.4)), int(p2[1] + dy * 0.4))
        cv2.line(img, ext_p1, ext_p2, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, "Plantar Baseline", (ext_p2[0] - 140, ext_p2[1] + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)

    # Calcaneal Pitch Tangent
    if "calcaneus" in axes:
        p_calc = axes["calcaneus"]
        p1 = (int(p_calc["p1"][0]), int(p_calc["p1"][1]))
        p2 = (int(p_calc["p2"][0]), int(p_calc["p2"][1]))
        cv2.line(img, p1, p2, (0, 165, 255), 3, cv2.LINE_AA)
        cv2.circle(img, p1, 5, (0, 165, 255), -1)
        cv2.circle(img, p2, 5, (0, 165, 255), -1)

    # Talus Longitudinal Axis (Meary Line 1)
    if "talus" in axes:
        p_tal = axes["talus"]
        p1 = (int(p_tal["p1"][0]), int(p_tal["p1"][1]))
        p2 = (int(p_tal["p2"][0]), int(p_tal["p2"][1]))
        # Extend line forward
        v = p_tal["vector"]
        ext_p2 = (int(p2[0] + v[0] * 120), int(p2[1] + v[1] * 120))
        cv2.line(img, p1, ext_p2, (255, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, "Talus Axis", (p1[0] - 20, p1[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 100, 100), 1, cv2.LINE_AA)

    # Metatarsal 1 Longitudinal Axis (Meary Line 2)
    if "mt1" in axes:
        p_mt1 = axes["mt1"]
        p1 = (int(p_mt1["p1"][0]), int(p_mt1["p1"][1]))
        p2 = (int(p_mt1["p2"][0]), int(p_mt1["p2"][1]))
        v = p_mt1["vector"]
        ext_p1 = (int(p1[0] - v[0] * 100), int(p1[1] - v[1] * 100))
        cv2.line(img, ext_p1, p2, (0, 0, 255), 3, cv2.LINE_AA)
        cv2.putText(img, "MT1 Axis", (p2[0] - 10, p2[1] + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 100, 255), 1, cv2.LINE_AA)

    # 3. Draw Modern Clinical Diagnostic HUD Card on Top Left
    staging = results.get("staging", "N/A")
    severity = results.get("severity_level", "N/A")
    meary_res = results.get("mearys_angle")
    pitch_res = results.get("calcaneal_pitch")

    # Severity badge background color
    if severity == "Severe":
        badge_color = (0, 0, 200)       # Red
    elif severity == "Moderate":
        badge_color = (0, 140, 255)     # Orange
    elif severity == "Mild":
        badge_color = (0, 200, 230)     # Yellow-Orange
    elif severity == "Normal":
        badge_color = (0, 180, 0)       # Green
    else:
        badge_color = (80, 80, 80)

    # Card Dimensions
    card_w, card_h = 320, 130
    cv2.rectangle(img, (10, 10), (10 + card_w, 10 + card_h), (25, 25, 25), -1)
    cv2.rectangle(img, (10, 10), (10 + card_w, 10 + card_h), (80, 80, 80), 1)

    # Header / Staging Title
    cv2.rectangle(img, (10, 10), (10 + card_w, 40), badge_color, -1)
    cv2.putText(img, f"DIAGNOSIS: {staging}", (18, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2, cv2.LINE_AA)

    # Metric Lines
    meary_txt = f"Meary's Angle: {meary_res['value_deg']} deg ({meary_res['type']})" if meary_res else "Meary's Angle: N/A"
    pitch_txt = f"Calcaneal Pitch: {pitch_res['value_deg']} deg ({pitch_res['status'].split('(')[0].strip()})" if pitch_res else "Calcaneal Pitch: N/A"
    bones_txt = f"Bones Detected: {len(results.get('detected_bones', []))} / 11 | {results.get('orientation', 'N/A')}"

    cv2.putText(img, meary_txt, (18, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(img, pitch_txt, (18, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(img, bones_txt, (18, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1, cv2.LINE_AA)

    return img
