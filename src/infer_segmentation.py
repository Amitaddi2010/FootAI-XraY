import os
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, Union
from PIL import Image
from ultralytics import YOLO

from src.angle_engine import OrthopedicFootAngleEngine
from src.visualizer import draw_diagnostic_overlay, BONE_COLORS
from src.explainability import RadiographicExplainabilityEngine


class PesPlanusRadiographicAnalyzer:
    """
    End-to-end diagnostic analyzer for weight-bearing lateral foot radiographs.
    Performs bone segmentation, biomechanical axis extraction, angle measurement,
    clinical staging, visual report generation, and explainability feature attribution.
    """

    def __init__(self, model_weights_path: str, conf_threshold: float = 0.25):
        self.weights_path = Path(model_weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Model weights not found at: {self.weights_path}")

        self.model = YOLO(str(self.weights_path))
        self.conf_threshold = conf_threshold
        self.angle_engine = OrthopedicFootAngleEngine()
        self.explainability_engine = RadiographicExplainabilityEngine()
        self.class_names = self.angle_engine.CLASS_NAMES

    def predict(
        self,
        image_input: Union[str, np.ndarray, Image.Image],
        conf: Optional[float] = None
    ) -> Tuple[np.ndarray, Dict[str, Any], Dict[str, np.ndarray], Dict[str, Any]]:
        """
        Runs full pipeline:
          1. Image preprocessing
          2. YOLO instance segmentation
          3. Mask extraction per bone class
          4. Biomechanical angle & clinical staging computation
          5. Annotated visual overlay generation
          6. Multi-level explainability (activation heatmap, morphometrics, reasoning trace)
          
        Returns:
          annotated_image (np.ndarray RGB)
          diagnostic_results (dict)
          extracted_masks (dict of name -> binary mask)
          explainability_data (dict with heatmap, morphometrics, and reasoning_trace)
        """
        confidence = conf if conf is not None else self.conf_threshold

        # Load image into numpy RGB
        if isinstance(image_input, (str, Path)):
            img_bgr = cv2.imread(str(image_input))
            if img_bgr is None:
                raise ValueError(f"Could not read image from {image_input}")
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        elif isinstance(image_input, Image.Image):
            img_rgb = np.array(image_input.convert("RGB"))
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        elif isinstance(image_input, np.ndarray):
            if len(image_input.shape) == 2:
                img_rgb = cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB)
                img_bgr = cv2.cvtColor(image_input, cv2.COLOR_GRAY2BGR)
            elif image_input.shape[2] == 3:
                img_rgb = image_input.copy()
                img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            elif image_input.shape[2] == 4:
                img_rgb = cv2.cvtColor(image_input, cv2.COLOR_RGBA2RGB)
                img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        else:
            raise TypeError("Unsupported image format")

        h, w = img_rgb.shape[:2]

        # Run segmentation inference
        results = self.model.predict(
            source=img_rgb,
            conf=confidence,
            imgsz=640,
            verbose=False
        )[0]

        masks_dict = {}

        if results.masks is not None and results.boxes is not None:
            raw_masks = results.masks.data.cpu().numpy()  # (N, H, W)
            boxes_cls = results.boxes.cls.cpu().numpy().astype(int)
            boxes_conf = results.boxes.conf.cpu().numpy()
            names_dict = results.names

            for idx, (mask_tensor, cls_id, box_conf) in enumerate(zip(raw_masks, boxes_cls, boxes_conf)):
                cls_name = names_dict.get(cls_id, f"Class_{cls_id}")
                
                # Resize mask to original image shape
                mask_resized = cv2.resize(
                    (mask_tensor > 0.5).astype(np.uint8),
                    (w, h),
                    interpolation=cv2.INTER_NEAREST
                )

                # Keep highest confidence mask per class or merge
                if cls_name in masks_dict:
                    masks_dict[cls_name] = np.maximum(masks_dict[cls_name], mask_resized)
                else:
                    masks_dict[cls_name] = mask_resized

        # Compute biomechanical angles & clinical staging
        diag_results = self.angle_engine.compute_all_metrics(masks_dict, (h, w))

        # Generate visual overlay
        annotated_bgr = draw_diagnostic_overlay(img_bgr, masks_dict, diag_results)
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        # Generate Explainability (XAI) Artefacts
        activation_heatmap = self.explainability_engine.generate_feature_activation_map(img_rgb, masks_dict)
        morphometrics = self.explainability_engine.generate_bone_morphometrics(masks_dict, (h, w))
        reasoning_trace = self.explainability_engine.generate_step_by_step_reasoning_trace(diag_results)

        explainability_data = {
            "activation_heatmap": activation_heatmap,
            "morphometrics": morphometrics,
            "reasoning_trace": reasoning_trace
        }

        return annotated_rgb, diag_results, masks_dict, explainability_data


if __name__ == "__main__":
    import sys
    weights = r"f:\Amit\Foot-Dectection\runs\segmentation\pesplanus_bones_seg\weights\best.pt"
    if os.path.exists(weights):
        analyzer = PesPlanusRadiographicAnalyzer(weights)
        test_img = r"f:\Amit\Foot-Dectection\dataset_yolo_seg\images\test\Pes_151R_jpg.rf.290b14339fb217d1d209bb57a7c6c192.jpg"
        if os.path.exists(test_img):
            annotated, res, _ = analyzer.predict(test_img)
            print("Test Prediction Diagnosis:", res["staging"])
            print("Meary's Angle:", res["mearys_angle"])
            print("Calcaneal Pitch:", res["calcaneal_pitch"])
