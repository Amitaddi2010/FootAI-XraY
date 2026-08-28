import os
import glob
import cv2
from src.infer_segmentation import PesPlanusRadiographicAnalyzer

def run_evaluation():
    weights = r"f:\Amit\Foot-Dectection\runs\segmentation\pesplanus_bones_seg\weights\best.pt"
    analyzer = PesPlanusRadiographicAnalyzer(weights, conf_threshold=0.25)

    test_imgs = glob.glob(r"f:\Amit\Foot-Dectection\dataset_yolo_seg\images\test\*.jpg")[:4]
    print(f"Running Explainability & Diagnosis verification on {len(test_imgs)} clinical radiographs...\n")

    os.makedirs("outputs/test_eval", exist_ok=True)

    for i, p in enumerate(test_imgs):
        fname = os.path.basename(p)
        annotated, res, masks, xai = analyzer.predict(p)

        out_annotated = os.path.join("outputs/test_eval", f"annotated_{fname}")
        out_saliency = os.path.join("outputs/test_eval", f"saliency_{fname}")
        
        cv2.imwrite(out_annotated, cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
        cv2.imwrite(out_saliency, cv2.cvtColor(xai["activation_heatmap"], cv2.COLOR_RGB2BGR))

        meary = res.get("mearys_angle")
        pitch = res.get("calcaneal_pitch")

        print(f"============================================================")
        print(f"CASE {i+1}: {fname}")
        print(f"  Diagnosis Staging : {res.get('staging')} [{res.get('severity_level')}]")
        if meary:
            print(f"  Meary's Angle     : {meary['value_deg']}° ({meary['status']})")
        if pitch:
            print(f"  Calcaneal Pitch   : {pitch['value_deg']}° ({pitch['status']})")
        
        print("\n  🔍 CLINICAL REASONING TRACE:")
        for step in xai.get("reasoning_trace", []):
            print(f"    - [{step['status']}] {step['step']}: {step['observation']}")
            print(f"      Rationale: {step['clinical_meaning']}")

        print("\n  📊 BONE MORPHOMETRIC HIGHLIGHTS:")
        for m in xai.get("morphometrics", [])[:4]:
            print(f"    - {m['bone_name']}: Area={m['area_px']}px ({m['area_pct']}%), AspectRatio={m['aspect_ratio']}, Solidity={m['solidity']}")
        print(f"============================================================\n")

if __name__ == "__main__":
    run_evaluation()
