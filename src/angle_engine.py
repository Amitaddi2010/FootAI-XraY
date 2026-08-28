import numpy as np
import cv2
from typing import Dict, List, Tuple, Optional, Any


class OrthopedicFootAngleEngine:
    """
    Biomechanical and radiographic angle calculation engine for weight-bearing
    lateral foot radiographs.
    
    Standardized metrics computed:
      1. Meary's Angle (Talus - 1st Metatarsal Axis Angle)
      2. Calcaneal Pitch Angle (Calcaneal Inclination Angle)
      3. Lateral Talocalcaneal Angle
      4. Diagnostic Staging for Pes Planus / Pes Cavus
    """

    CLASS_NAMES = [
        "Calcaneus",
        "Cuboid",
        "Fibula",
        "Lateral Cuneiform",
        "Medial Cuneiform",
        "Metatarsal 1",
        "Metatarsal 5",
        "Navicular",
        "Phalanges",
        "Talus",
        "Tibia"
    ]

    def __init__(self):
        pass

    def compute_all_metrics(
        self,
        masks: Dict[str, np.ndarray],
        image_shape: Tuple[int, int]
    ) -> Dict[str, Any]:
        """
        Takes dictionary of binary masks (or polygon point arrays) keyed by class name.
        Returns extracted axes, landmark coordinates, calculated angles, and clinical staging.
        """
        h, w = image_shape[:2]
        results = {
            "image_shape": (h, w),
            "detected_bones": list(masks.keys()),
            "orientation": "Unknown",
            "mearys_angle": None,
            "calcaneal_pitch": None,
            "talocalcaneal_angle": None,
            "staging": "Insufficient Bones Detected",
            "severity_level": "N/A",
            "findings": [],
            "axes": {},
            "landmarks": {}
        }

        # Verify key bones
        has_talus = "Talus" in masks and np.sum(masks["Talus"]) > 50
        has_calc = "Calcaneus" in masks and np.sum(masks["Calcaneus"]) > 50
        has_mt1 = "Metatarsal 1" in masks and np.sum(masks["Metatarsal 1"]) > 50
        has_mt5 = "Metatarsal 5" in masks and np.sum(masks["Metatarsal 5"]) > 50

        if not (has_talus or has_calc):
            results["findings"].append("Critical rearfoot bones (Talus/Calcaneus) missing.")
            return results

        # 1. Determine Foot Laterality (Facing Left vs. Right)
        orientation = self._determine_foot_orientation(masks, w)
        results["orientation"] = orientation

        # 2. Extract Talus Axis
        talus_axis = None
        if has_talus:
            talus_axis = self._compute_talus_axis(masks["Talus"], orientation)
            if talus_axis:
                results["axes"]["talus"] = talus_axis

        # 3. Extract Metatarsal 1 Axis
        mt1_axis = None
        if has_mt1:
            mt1_axis = self._compute_metatarsal_axis(masks["Metatarsal 1"], orientation)
            if mt1_axis:
                results["axes"]["mt1"] = mt1_axis

        # 4. Extract Calcaneal Pitch Axis & Plantar Baseline
        calc_tangent = None
        plantar_line = None
        if has_calc:
            calc_tangent, plantar_line, calc_landmarks = self._compute_calcaneal_pitch_lines(
                masks["Calcaneus"],
                masks.get("Metatarsal 5", masks.get("Metatarsal 1")),
                orientation,
                w, h
            )
            if calc_tangent:
                results["axes"]["calcaneus"] = calc_tangent
            if plantar_line:
                results["axes"]["plantar_baseline"] = plantar_line
            results["landmarks"]["calcaneus"] = calc_landmarks

        # 5. Compute Meary's Angle (Talus vs. Metatarsal 1)
        if talus_axis and mt1_axis:
            mearys_deg, mearys_type = self._calculate_mearys_angle(talus_axis, mt1_axis, orientation)
            results["mearys_angle"] = {
                "value_deg": round(mearys_deg, 1),
                "type": mearys_type,
                "normal_range": "-4.0° to +4.0°",
                "status": self._evaluate_mearys_status(mearys_deg)
            }

        # 6. Compute Calcaneal Pitch
        if calc_tangent and plantar_line:
            pitch_deg = self._calculate_calcaneal_pitch(calc_tangent, plantar_line, orientation)
            results["calcaneal_pitch"] = {
                "value_deg": round(pitch_deg, 1),
                "normal_range": "18.0° to 30.0°",
                "status": self._evaluate_pitch_status(pitch_deg)
            }

        # 7. Compute Talocalcaneal Angle
        if talus_axis and calc_tangent:
            tca_deg = self._calculate_talocalcaneal_angle(talus_axis, calc_tangent)
            results["talocalcaneal_angle"] = {
                "value_deg": round(tca_deg, 1),
                "normal_range": "25.0° to 45.0°",
                "status": "Normal" if 25.0 <= tca_deg <= 45.0 else ("Increased (>45°)" if tca_deg > 45.0 else "Decreased (<25°)")
            }

        # 8. Clinical Staging Synthesis
        staging, severity, findings = self._synthesize_clinical_staging(results)
        results["staging"] = staging
        results["severity_level"] = severity
        results["findings"].extend(findings)

        return results

    # -------------------------------------------------------------
    # GEOMETRIC COMPUTATION SUBROUTINES
    # -------------------------------------------------------------

    def _determine_foot_orientation(self, masks: Dict[str, np.ndarray], img_width: int) -> str:
        """Determines if the foot is oriented pointing to the right or left."""
        anterior_x = []
        posterior_x = []

        for name in ["Metatarsal 1", "Metatarsal 5", "Phalanges"]:
            if name in masks and np.sum(masks[name]) > 0:
                y_idx, x_idx = np.where(masks[name] > 0)
                anterior_x.extend(x_idx.tolist())

        for name in ["Calcaneus", "Tibia", "Fibula"]:
            if name in masks and np.sum(masks[name]) > 0:
                y_idx, x_idx = np.where(masks[name] > 0)
                posterior_x.extend(x_idx.tolist())

        if anterior_x and posterior_x:
            if np.mean(anterior_x) > np.mean(posterior_x):
                return "Right-Facing"
            else:
                return "Left-Facing"

        return "Right-Facing"  # Default assumption

    def _compute_talus_axis(self, mask: np.ndarray, orientation: str) -> Optional[Dict[str, Any]]:
        """
        Computes the anatomical longitudinal axis of the Talus through the center of the body
        and the talar head/neck.
        """
        contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return None
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) < 50:
            return None

        # PCA orientation
        pts = c.reshape(-1, 2).astype(np.float32)
        mean, eigenvectors = cv2.PCACompute(pts, mean=None)
        center = mean[0]
        v1 = eigenvectors[0]  # Primary eigenvector

        # Ensure vector points anteriorly (towards toes)
        if orientation == "Right-Facing" and v1[0] < 0:
            v1 = -v1
        elif orientation == "Left-Facing" and v1[0] > 0:
            v1 = -v1

        # Project points onto line to get proper endpoints
        projections = np.dot(pts - center, v1)
        min_p, max_p = np.min(projections), np.max(projections)

        pt_post = center + v1 * min_p
        pt_ant = center + v1 * max_p

        return {
            "p1": (float(pt_post[0]), float(pt_post[1])),
            "p2": (float(pt_ant[0]), float(pt_ant[1])),
            "vector": (float(v1[0]), float(v1[1])),
            "center": (float(center[0]), float(center[1]))
        }

    def _compute_metatarsal_axis(self, mask: np.ndarray, orientation: str) -> Optional[Dict[str, Any]]:
        """
        Computes the longitudinal diaphyseal axis of the 1st Metatarsal (from proximal base to distal head).
        """
        contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return None
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) < 50:
            return None

        pts = c.reshape(-1, 2).astype(np.float32)
        mean, eigenvectors = cv2.PCACompute(pts, mean=None)
        center = mean[0]
        v1 = eigenvectors[0]

        # Ensure vector points anteriorly (towards toes/distal head)
        if orientation == "Right-Facing" and v1[0] < 0:
            v1 = -v1
        elif orientation == "Left-Facing" and v1[0] > 0:
            v1 = -v1

        projections = np.dot(pts - center, v1)
        min_p, max_p = np.min(projections), np.max(projections)

        pt_proximal = center + v1 * min_p  # Base
        pt_distal = center + v1 * max_p    # Head

        return {
            "p1": (float(pt_proximal[0]), float(pt_proximal[1])),
            "p2": (float(pt_distal[0]), float(pt_distal[1])),
            "vector": (float(v1[0]), float(v1[1])),
            "center": (float(center[0]), float(center[1]))
        }

    def _compute_calcaneal_pitch_lines(
        self,
        calc_mask: np.ndarray,
        forefoot_mask: Optional[np.ndarray],
        orientation: str,
        img_w: int,
        img_h: int
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], Dict[str, Any]]:
        """
        Finds the inferior tangent border of the calcaneus and the plantar reference line.
        """
        landmarks = {}
        contours, _ = cv2.findContours((calc_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return None, None, landmarks
        c = max(contours, key=cv2.contourArea)
        pts = c.reshape(-1, 2).astype(np.float32)

        # 1. Calcaneal Tuberosity (lowest posterior point)
        # 2. Anterior Process / Calcaneocuboid inferior articulation
        if orientation == "Right-Facing":
            # Posterior is leftmost, Anterior is rightmost within calcaneus
            post_half = pts[pts[:, 0] < np.percentile(pts[:, 0], 35)]
            ant_half = pts[pts[:, 0] > np.percentile(pts[:, 0], 65)]
        else:
            post_half = pts[pts[:, 0] > np.percentile(pts[:, 0], 65)]
            ant_half = pts[pts[:, 0] < np.percentile(pts[:, 0], 35)]

        if len(post_half) == 0:
            post_half = pts
        if len(ant_half) == 0:
            ant_half = pts

        # Lowest point in posterior region (highest Y in pixel coordinates)
        p_post_lowest = post_half[np.argmax(post_half[:, 1])]
        # Lowest point in anterior process region
        p_ant_lowest = ant_half[np.argmax(ant_half[:, 1])]

        landmarks["calc_tuberosity"] = (float(p_post_lowest[0]), float(p_post_lowest[1]))
        landmarks["calc_anterior_joint"] = (float(p_ant_lowest[0]), float(p_ant_lowest[1]))

        # Calcaneal tangent axis
        calc_vec = p_ant_lowest - p_post_lowest
        norm = np.linalg.norm(calc_vec)
        if norm > 0:
            calc_vec = calc_vec / norm

        calc_axis = {
            "p1": (float(p_post_lowest[0]), float(p_post_lowest[1])),
            "p2": (float(p_ant_lowest[0]), float(p_ant_lowest[1])),
            "vector": (float(calc_vec[0]), float(calc_vec[1]))
        }

        # Plantar reference baseline: from Calcaneal tuberosity to forefoot lowest contact
        if forefoot_mask is not None and np.sum(forefoot_mask) > 0:
            ff_y, ff_x = np.where(forefoot_mask > 0)
            # Find the most plantar (highest Y) points of forefoot
            lowest_idx = np.argmax(ff_y)
            p_forefoot_lowest = np.array([ff_x[lowest_idx], ff_y[lowest_idx]], dtype=np.float32)
        else:
            # Fallback horizontal baseline passing through calcaneal tuberosity
            dx = 300 if orientation == "Right-Facing" else -300
            p_forefoot_lowest = np.array([p_post_lowest[0] + dx, p_post_lowest[1]], dtype=np.float32)

        landmarks["forefoot_contact"] = (float(p_forefoot_lowest[0]), float(p_forefoot_lowest[1]))

        plantar_vec = p_forefoot_lowest - p_post_lowest
        p_norm = np.linalg.norm(plantar_vec)
        if p_norm > 0:
            plantar_vec = plantar_vec / p_norm

        plantar_line = {
            "p1": (float(p_post_lowest[0]), float(p_post_lowest[1])),
            "p2": (float(p_forefoot_lowest[0]), float(p_forefoot_lowest[1])),
            "vector": (float(plantar_vec[0]), float(plantar_vec[1]))
        }

        return calc_axis, plantar_line, landmarks

    def _calculate_mearys_angle(
        self,
        talus_axis: Dict[str, Any],
        mt1_axis: Dict[str, Any],
        orientation: str
    ) -> Tuple[float, str]:
        """
        Calculates the angle between the long axis of the Talus and 1st Metatarsal.
        Returns:
            angle_degrees (positive = plantar apex / flatfoot, negative = dorsal apex / cavus)
            apex_direction ("Plantar Apex (Flatfoot)" or "Dorsal Apex (High Arch)" or "Neutral")
        """
        v_talus = np.array(talus_axis["vector"])
        v_mt1 = np.array(mt1_axis["vector"])

        # Dot product angle in degrees
        cos_theta = np.clip(np.dot(v_talus, v_mt1), -1.0, 1.0)
        angle_deg = float(np.degrees(np.arccos(cos_theta)))

        # Determine if apex is directed plantarly (downward) or dorsally (upward)
        # In image coordinates, Y increases downward.
        # Slope of talus vs mt1:
        slope_talus = v_talus[1] / (abs(v_talus[0]) + 1e-6)
        slope_mt1 = v_mt1[1] / (abs(v_mt1[0]) + 1e-6)

        # Talus diving downward steeper than MT1 indicates plantar apex / arch collapse
        if slope_talus > slope_mt1:
            signed_angle = angle_deg
            apex = "Plantar Apex (Flatfoot Trend)" if angle_deg > 4.0 else "Collinear Alignment"
        else:
            signed_angle = -angle_deg
            apex = "Dorsal Apex (Cavus Trend)" if angle_deg > 4.0 else "Collinear Alignment"

        return signed_angle, apex

    def _calculate_calcaneal_pitch(
        self,
        calc_tangent: Dict[str, Any],
        plantar_line: Dict[str, Any],
        orientation: str
    ) -> float:
        """
        Calculates the inclination angle of the calcaneus relative to the ground/plantar baseline.
        """
        v_calc = np.array(calc_tangent["vector"])
        v_plantar = np.array(plantar_line["vector"])

        cos_theta = np.clip(np.dot(v_calc, v_plantar), -1.0, 1.0)
        pitch_deg = float(np.degrees(np.arccos(cos_theta)))
        return pitch_deg

    def _calculate_talocalcaneal_angle(
        self,
        talus_axis: Dict[str, Any],
        calc_axis: Dict[str, Any]
    ) -> float:
        """Calculates the lateral divergence angle between talus and calcaneus."""
        v_t = np.array(talus_axis["vector"])
        v_c = np.array(calc_axis["vector"])
        cos_theta = np.clip(np.dot(v_t, v_c), -1.0, 1.0)
        return float(np.degrees(np.arccos(cos_theta)))

    def _evaluate_mearys_status(self, deg: float) -> str:
        if -4.0 <= deg <= 4.0:
            return "Normal Alignment (0° ± 4°)"
        elif 4.0 < deg <= 15.0:
            return "Mild Arch Sagging (+4° to +15°)"
        elif 15.0 < deg <= 25.0:
            return "Moderate Arch Sagging (+15° to +25°)"
        elif deg > 25.0:
            return "Severe Arch Collapse (> +25°)"
        else:
            return "Pes Cavus / High Arch (< -4°)"

    def _evaluate_pitch_status(self, pitch: float) -> str:
        if 18.0 <= pitch <= 30.0:
            return "Normal Inclination (18°–30°)"
        elif 14.0 <= pitch < 18.0:
            return "Mild Pitch Reduction (14°–17.9°)"
        elif 10.0 <= pitch < 14.0:
            return "Moderate Pitch Reduction (10°–13.9°)"
        elif pitch < 10.0:
            return "Severe Pitch Reduction / Flatfoot (<10°)"
        else:
            return "Increased Pitch / High Arch (>30°)"

    def _synthesize_clinical_staging(self, res: Dict[str, Any]) -> Tuple[str, str, List[str]]:
        findings = []
        meary = res.get("mearys_angle")
        pitch = res.get("calcaneal_pitch")

        m_deg = meary["value_deg"] if meary else None
        p_deg = pitch["value_deg"] if pitch else None

        score = 0  # Higher indicates more severe flatfoot

        if m_deg is not None:
            if m_deg > 25.0:
                score += 3
                findings.append("Severe plantar breakdown of Meary's axis (>25°).")
            elif m_deg > 15.0:
                score += 2
                findings.append("Moderate plantar deviation of Meary's axis (15°–25°).")
            elif m_deg > 4.0:
                score += 1
                findings.append("Mild plantar deviation of Meary's axis (4°–15°).")
            elif m_deg < -4.0:
                score -= 2
                findings.append("Dorsal angulation of Meary's axis consistent with Pes Cavus.")
            else:
                findings.append("Meary's line shows continuous colinear longitudinal alignment.")

        if p_deg is not None:
            if p_deg < 10.0:
                score += 3
                findings.append("Severe calcaneal pitch loss (<10°).")
            elif p_deg < 14.0:
                score += 2
                findings.append("Moderate calcaneal pitch loss (10°–14°).")
            elif p_deg < 18.0:
                score += 1
                findings.append("Mild calcaneal pitch reduction (14°–18°).")
            elif p_deg > 30.0:
                score -= 2
                findings.append("Elevated calcaneal pitch (>30°) suggestive of Pes Cavus.")
            else:
                findings.append("Calcaneal inclination angle is preserved within normal physiological range.")

        # Staging synthesis
        if score >= 4:
            return "Severe Pes Planus (Flatfoot)", "Severe", findings
        elif score >= 2:
            return "Moderate Pes Planus (Flatfoot)", "Moderate", findings
        elif score == 1:
            return "Mild Pes Planus (Flatfoot)", "Mild", findings
        elif score <= -2:
            return "Pes Cavus (High Arch)", "High Arch", findings
        else:
            return "Normal Foot Alignment", "Normal", findings
