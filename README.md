# FootAI-XraY: Deep Multi-Bone Instance Segmentation & Biomechanical Angle Extraction for Weight-Bearing Foot Radiographs

[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-18.0-61DAFB?style=flat&logo=react&logoColor=black)](https://reactjs.org/)
[![YOLO11](https://img.shields.io/badge/YOLO11--seg-Ultralytics-0055FF?style=flat)](https://ultralytics.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An explainable, end-to-end orthopedic computer-aided diagnosis (CAD) workstation for automated radiographic assessment of **pes planus (flatfoot)** and arch alignment from standard weight-bearing lateral foot radiographs.

---

## 🌟 Key Capabilities

* **Multi-Bone Instance Segmentation:** Deep segmentation across 11 osseous classes (*Calcaneus, Talus, Metatarsal 1, Metatarsal 5, Tibia, Fibula, Navicular, Cuboid, Cuneiforms, Phalanges*).
* **Automated Biomechanical Geometry:** Closed-form extraction of **Meary's Angle**, **Calcaneal Pitch**, and the **Lateral Talocalcaneal Angle** using Principal Component Analysis (PCA) and cortical boundary fitting.
* **5-Tier Clinical Staging:** Automated categorization into *Normal Alignment, Mild Pes Planus, Moderate Pes Planus, Severe Pes Planus, and Pes Cavus*.
* **Quantitative Saliency & Reasoning Trace:** Real-time deep feature activation maps and deterministic step-by-step diagnostic reasoning traces.
* **Modern Clinical Workstation:** React + Tailwind/Vite frontend connected to a FastAPI backend with drag-and-drop analysis, 4-way viewport switcher (*AI Overlay, Saliency Heatmap, Original, Split View*), real-time sensitivity controls, and Arch Severity Meter.
* **Real-Time Speed:** ~3.9 ms GPU inference latency.

---

## 📂 System Architecture

```
                       [ Weight-Bearing Lateral Radiograph ]
                                         │
                                         ▼
                    [ YOLO11 Multi-Bone Instance Segmentation ]
                    (Calcaneus, Talus, MT1, Tibia, Navicular, etc.)
                                         │
                                         ▼
                   [ Biomechanical Eigenvector & Tangent Engine ]
                   ┌─────────────────────┴─────────────────────┐
                   ▼                                           ▼
         [ Meary's Angle: Talus-MT1 ]               [ Calcaneal Pitch Angle ]
         (Normal: 0° ± 4°; Sag: > +4°)              (Normal: 18°–30°; Flat: <18°)
                   └─────────────────────┬─────────────────────┘
                                         ▼
                   [ Multi-Metric Clinical Staging & Severity Engine ]
                   (Normal / Mild / Moderate / Severe Flatfoot / Cavus)
                                         │
                                         ▼
                 [ Interactive Web Workstation & Diagnostic Report ]
```

---

## 🚀 Quickstart Guide

### 1. Prerequisites
* Python 3.10+ (PyTorch 2.0+ with CUDA support recommended)
* Node.js 18+ (for frontend development)

### 2. Installation

```bash
# Clone the repository
git clone https://github.com/Amitaddi2010/FootAI-XraY.git
cd FootAI-XraY

# Install Python dependencies
pip install ultralytics fastapi uvicorn opencv-python numpy pandas pillow
```

### 3. Launch Clinical Workstation

```bash
# Start FastAPI backend (serves compiled React frontend on port 7860)
python server.py
```

Open your browser and navigate to **`http://localhost:7860`**.

---

## 🛠️ Frontend Development (Optional)

```bash
cd frontend
npm install
npm run dev      # Local Vite dev server on http://localhost:5173
npm run build    # Compile production bundle into frontend/dist/
```

---

## 📁 Repository Structure

```
FootAI-XraY/
├── frontend/               # React + Vite orthopedic workstation UI
│   ├── src/                # React components, viewport switchers, severity meter
│   └── dist/               # Pre-compiled static production bundle
├── src/                    # Core Python AI and geometric engine modules
│   ├── angle_engine.py     # Closed-form PCA eigenvector & tangent calculations
│   ├── explainability.py   # Saliency heatmaps & diagnostic decision traces
│   ├── infer_segmentation.py# Main segmentation coordinator
│   └── visualizer.py       # Color-coded osseous mask & vector overlay renderer
├── static/                 # Static assets and sample radiographs
├── weights/                # Trained YOLO11 segmentation weights (best.pt)
├── server.py               # FastAPI production server with REST API
├── app.py                  # Standalone CLI / Gradio evaluation script
└── README.md
```

---

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
