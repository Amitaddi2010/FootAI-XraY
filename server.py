import os
import io
import base64
import glob
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import uvicorn
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from src.infer_segmentation import PesPlanusRadiographicAnalyzer

app = FastAPI(title="OrthoVision 2026 — Radiographic Pes Planus CAD Suite")

# Enable CORS for React dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).parent
FRONTEND_DIST = BASE_DIR / "frontend" / "dist"
STATIC_DIR = BASE_DIR / "static"
WEIGHTS_PATH = BASE_DIR / "weights" / "best.pt"
if not WEIGHTS_PATH.exists():
    WEIGHTS_PATH = BASE_DIR / "runs" / "segmentation" / "pesplanus_bones_seg" / "weights" / "best.pt"
TEST_IMG_DIR = BASE_DIR / "dataset_yolo_seg" / "images" / "test"

# Serve React build assets
if (FRONTEND_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")

# Serve legacy static if needed
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Lazy-loaded analyzer instance
analyzer = None


def get_analyzer(conf: float = 0.25):
    global analyzer
    if analyzer is None:
        if not WEIGHTS_PATH.exists():
            # Check fallback path
            alt_path = BASE_DIR / "runs" / "segment" / "runs" / "segmentation" / "pesplanus_bones_seg" / "weights" / "best.pt"
            if alt_path.exists():
                analyzer = PesPlanusRadiographicAnalyzer(str(alt_path), conf_threshold=conf)
            else:
                raise RuntimeError(f"Weights file not found at {WEIGHTS_PATH}")
        else:
            analyzer = PesPlanusRadiographicAnalyzer(str(WEIGHTS_PATH), conf_threshold=conf)
    analyzer.conf_threshold = conf
    return analyzer


def ndarray_to_base64_jpeg(img_rgb: np.ndarray, quality: int = 90) -> str:
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    _, buffer = cv2.imencode('.jpg', img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    b64 = base64.b64encode(buffer).decode('utf-8')
    return f"data:image/jpeg;base64,{b64}"


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    react_index = FRONTEND_DIST / "index.html"
    if react_index.exists():
        with open(react_index, "r", encoding="utf-8") as f:
            return f.read()
    
    legacy_index = STATIC_DIR / "index.html"
    if legacy_index.exists():
        with open(legacy_index, "r", encoding="utf-8") as f:
            return f.read()
    raise HTTPException(status_code=404, detail="index.html not found")


@app.get("/api/test-cases")
async def list_test_cases():
    """Returns pre-loaded sample test cases with thumbnail previews."""
    cases = []
    test_files = glob.glob(str(TEST_IMG_DIR / "*.jpg"))
    if not test_files:
        test_files = glob.glob(str(STATIC_DIR / "samples" / "*.jpg"))
    for idx, p in enumerate(test_files[:12]):
        filename = Path(p).name
        laterality = "Left Foot" if "L" in filename else ("Right Foot" if "R" in filename else "Foot")
        cases.append({
            "id": idx + 1,
            "filename": filename,
            "laterality": laterality,
            "path": p
        })
    return {"cases": cases}


@app.get("/api/test-image/{filename}")
async def get_test_image(filename: str):
    file_path = TEST_IMG_DIR / filename
    if not file_path.exists():
        file_path = STATIC_DIR / "samples" / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(file_path)


@app.post("/api/analyze")
async def analyze_radiograph(
    file: Optional[UploadFile] = File(None),
    test_filename: Optional[str] = Form(None),
    conf_threshold: float = Form(0.25)
):
    """
    Main diagnostic API endpoint:
    Processes radiograph and returns base64 images, angles, staging, reasoning trace, and morphometrics.
    """
    try:
        if file is not None and file.filename:
            contents = await file.read()
            nparr = np.frombuffer(contents, np.uint8)
            img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise HTTPException(status_code=400, detail="Invalid image file")
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            source_name = file.filename
        elif test_filename:
            file_path = TEST_IMG_DIR / test_filename
            if not file_path.exists():
                file_path = STATIC_DIR / "samples" / test_filename
            if not file_path.exists():
                raise HTTPException(status_code=404, detail=f"Sample {test_filename} not found")
            img_bgr = cv2.imread(str(file_path))
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            source_name = test_filename
        else:
            raise HTTPException(status_code=400, detail="No image provided")

        # Run inference and clinical explainability
        current_analyzer = get_analyzer(conf=conf_threshold)
        annotated_rgb, diag_results, masks, xai_data = current_analyzer.predict(img_rgb, conf=conf_threshold)

        # Base64 image conversions
        raw_b64 = ndarray_to_base64_jpeg(img_rgb)
        annotated_b64 = ndarray_to_base64_jpeg(annotated_rgb)
        saliency_b64 = ndarray_to_base64_jpeg(xai_data["activation_heatmap"])

        return {
            "success": True,
            "source_name": source_name,
            "raw_image": raw_b64,
            "annotated_image": annotated_b64,
            "saliency_image": saliency_b64,
            "diagnostics": diag_results,
            "morphometrics": xai_data.get("morphometrics", []),
            "reasoning_trace": xai_data.get("reasoning_trace", []),
            "all_classes": current_analyzer.class_names
        }

    except Exception as e:
        import traceback
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": str(e), "traceback": traceback.format_exc()}
        )


if __name__ == "__main__":
    uvicorn.run("server:app", host="127.0.0.1", port=7860, reload=False)
