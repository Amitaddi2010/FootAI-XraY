import React, { useState, useRef, useEffect } from 'react';
import { 
  UploadCloud, 
  Printer, 
  Eye, 
  Activity, 
  Layers, 
  Flame, 
  SplitSquareVertical, 
  CheckCircle2, 
  AlertTriangle, 
  ChevronDown, 
  ChevronUp, 
  Sparkles,
  RefreshCw,
  FileText
} from 'lucide-react';

const API_BASE = "http://127.0.0.1:7860";

const BONE_PALETTE = {
  "Calcaneus": { color: "#3250e6", label: "Calcaneus (Heel Bone)" },
  "Talus": { color: "#ffe119", label: "Talus (Ankle Joint)" },
  "Tibia": { color: "#0082c8", label: "Tibia (Shin Bone)" },
  "Fibula": { color: "#f58231", label: "Fibula (Outer Ankle)" },
  "Metatarsal 1": { color: "#f032e6", label: "1st Metatarsal (Big Toe Axis)" },
  "Metatarsal 5": { color: "#d2f53c", label: "5th Metatarsal (Outer Edge)" },
  "Navicular": { color: "#fabebe", label: "Navicular (Arch Keystone)" },
  "Cuboid": { color: "#3cb44b", label: "Cuboid (Midfoot Support)" },
  "Medial Cuneiform": { color: "#46f0f0", label: "Medial Cuneiform" },
  "Lateral Cuneiform": { color: "#911eb4", label: "Lateral Cuneiform" },
  "Phalanges": { color: "#008080", label: "Phalanges (Toes)" }
};

export default function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [loading, setLoading] = useState(false);
  const [analysisResult, setAnalysisResult] = useState(null);
  const [viewMode, setViewMode] = useState("annotated"); // annotated | saliency | raw | split
  const [confidence, setConfidence] = useState(0.25);
  const [showDetails, setShowDetails] = useState(false);
  const [testCases, setTestCases] = useState([]);
  const [selectedCaseName, setSelectedCaseName] = useState("");

  const fileInputRef = useRef(null);

  useEffect(() => {
    // Load sample cases
    fetch(`${API_BASE}/api/test-cases`)
      .then(res => res.json())
      .then(data => {
        if (data.cases) {
          setTestCases(data.cases);
          if (data.cases.length > 0) {
            // Auto-load first case for immediate demonstration
            loadSampleCase(data.cases[2] || data.cases[0]);
          }
        }
      })
      .catch(err => console.error("Error fetching cases:", err));
  }, []);

  const handleFileUpload = (file) => {
    if (!file) return;
    setSelectedFile(file);
    setSelectedCaseName(file.name);
    setPreviewUrl(URL.createObjectURL(file));
    analyzeImage(file, null, confidence);
  };

  const loadSampleCase = (caseItem) => {
    setSelectedFile(null);
    setSelectedCaseName(caseItem.filename);
    setPreviewUrl(`${API_BASE}/api/test-image/${caseItem.filename}`);
    analyzeImage(null, caseItem.filename, confidence);
  };

  const analyzeImage = async (fileObj, sampleFilename, confVal) => {
    setLoading(true);
    const formData = new FormData();
    formData.append("conf_threshold", confVal || confidence);

    if (fileObj) {
      formData.append("file", fileObj);
    } else if (sampleFilename) {
      formData.append("test_filename", sampleFilename);
    } else if (selectedCaseName) {
      formData.append("test_filename", selectedCaseName);
    } else {
      setLoading(false);
      return;
    }

    try {
      const response = await fetch(`${API_BASE}/api/analyze`, {
        method: "POST",
        body: formData
      });
      const data = await response.json();
      if (data.success) {
        setAnalysisResult(data);
      } else {
        alert("Analysis error: " + (data.error || "Unknown"));
      }
    } catch (error) {
      console.error("API Call Failed:", error);
    } finally {
      setLoading(false);
    }
  };

  const handleConfidenceChange = (e) => {
    const newConf = parseFloat(e.target.value);
    setConfidence(newConf);
    if (selectedFile || selectedCaseName) {
      analyzeImage(selectedFile, selectedCaseName, newConf);
    }
  };

  const diag = analysisResult?.diagnostics || {};
  const morphometrics = analysisResult?.morphometrics || [];
  const severity = diag.severity_level || "Normal";

  return (
    <div className="app-container">
      {/* 1. Header Navigation */}
      <header className="header">
        <div className="header-brand">
          <div className="logo-badge">
            <Activity className="icon-blue" size={20} />
          </div>
          <div>
            <h1 className="brand-text">Foot<strong>AI</strong> <span className="tag-pill blue">CAD 2026</span></h1>
          </div>
        </div>

        <div className="header-actions">
          <button 
            className="btn-primary" 
            onClick={() => fileInputRef.current?.click()}
          >
            <UploadCloud size={16} />
            <span>Upload X-Ray</span>
          </button>
          <input 
            type="file" 
            ref={fileInputRef} 
            onChange={(e) => handleFileUpload(e.target.files[0])} 
            accept="image/*" 
            style={{ display: 'none' }} 
          />

          <button className="btn-outline" onClick={() => window.print()}>
            <Printer size={15} />
            <span>Print Report</span>
          </button>
        </div>
      </header>

      <main className="content-layout">
        
        {/* 2. Quick Demo Samples Strip */}
        <section className="sample-strip">
          <div className="strip-title">
            <Sparkles size={14} className="icon-blue" />
            <span>Quick Sample X-Rays:</span>
          </div>
          <div className="sample-buttons">
            {testCases.slice(0, 5).map((c, i) => (
              <button 
                key={c.id} 
                className={`sample-btn ${selectedCaseName === c.filename ? 'active' : ''}`}
                onClick={() => loadSampleCase(c)}
              >
                <span>Case #{i + 1} ({c.laterality})</span>
              </button>
            ))}
          </div>
        </section>

        {/* 3. Main 2-Column Workstation Grid */}
        <div className="workspace-grid">
          
          {/* LEFT COLUMN: Radiograph Viewer Canvas */}
          <div className="viewer-card">
            <div className="viewer-toolbar">
              <div className="view-mode-tabs">
                <button 
                  className={`vtab ${viewMode === 'annotated' ? 'active' : ''}`}
                  onClick={() => setViewMode('annotated')}
                >
                  <Eye size={14} />
                  <span>AI Overlay</span>
                </button>
                <button 
                  className={`vtab ${viewMode === 'saliency' ? 'active' : ''}`}
                  onClick={() => setViewMode('saliency')}
                >
                  <Flame size={14} />
                  <span>Heatmap</span>
                </button>
                <button 
                  className={`vtab ${viewMode === 'raw' ? 'active' : ''}`}
                  onClick={() => setViewMode('raw')}
                >
                  <Layers size={14} />
                  <span>Original</span>
                </button>
                <button 
                  className={`vtab ${viewMode === 'split' ? 'active' : ''}`}
                  onClick={() => setViewMode('split')}
                >
                  <SplitSquareVertical size={14} />
                  <span>Split</span>
                </button>
              </div>

              <div className="slider-control">
                <span className="slider-label">Sensitivity: <strong>{confidence.toFixed(2)}</strong></span>
                <input 
                  type="range" 
                  min="0.10" 
                  max="0.80" 
                  step="0.05" 
                  value={confidence} 
                  onChange={handleConfidenceChange} 
                />
              </div>
            </div>

            {/* Viewer Display Stage */}
            <div className="viewer-stage">
              {loading && (
                <div className="loading-overlay">
                  <RefreshCw className="spinner" size={28} />
                  <span>Analyzing foot bone geometry...</span>
                </div>
              )}

              {viewMode === 'split' ? (
                <div className="stage-split">
                  <div className="split-pane">
                    <span className="pane-badge">Original X-Ray</span>
                    <img src={analysisResult?.raw_image || previewUrl} alt="Raw" className="stage-img" />
                  </div>
                  <div className="split-pane">
                    <span className="pane-badge highlight">AI Segmentation</span>
                    <img src={analysisResult?.annotated_image || previewUrl} alt="AI" className="stage-img" />
                  </div>
                </div>
              ) : (
                <div className="stage-single">
                  <img 
                    src={
                      viewMode === 'raw' 
                        ? (analysisResult?.raw_image || previewUrl)
                        : viewMode === 'saliency'
                        ? (analysisResult?.saliency_image || previewUrl)
                        : (analysisResult?.annotated_image || previewUrl)
                    } 
                    alt="Foot Radiograph" 
                    className="stage-img" 
                  />
                  <span className="watermark-tag">
                    {viewMode === 'raw' ? 'Raw X-Ray' : viewMode === 'saliency' ? 'Cortical Saliency' : 'AI Diagnostic Overlay'}
                  </span>
                </div>
              )}
            </div>

            {/* Color Legend */}
            <div className="legend-card">
              <span className="legend-heading">Identified Foot Bones (Color Legend):</span>
              <div className="legend-chips">
                {Object.keys(BONE_PALETTE).map((boneKey) => {
                  const item = BONE_PALETTE[boneKey];
                  const isDetected = diag.detected_bones?.includes(boneKey);
                  if (!isDetected && analysisResult) return null;
                  return (
                    <span key={boneKey} className="legend-chip">
                      <span className="color-dot" style={{ backgroundColor: item.color }}></span>
                      <span>{item.label}</span>
                    </span>
                  );
                })}
              </div>
            </div>
          </div>

          {/* RIGHT COLUMN: Diagnostic Summary Ledger */}
          <div className="ledger-card">
            
            {/* Verdict Hero Banner */}
            <div className={`verdict-banner ${severity.toLowerCase()}`}>
              <div className="verdict-header">
                <span className="verdict-eyebrow">Overall Clinical Assessment</span>
                <span className="severity-pill">{severity.toUpperCase()}</span>
              </div>
              <h2 className="verdict-title">{diag.staging || "Normal Foot Alignment"}</h2>
              <p className="verdict-desc">
                {severity === "Normal" 
                  ? "The foot arch is well-preserved with normal physiological alignment across all medial and rearfoot bone axes."
                  : severity === "Mild"
                  ? "Early or mild flattening of the arch is detected. Calcaneal tilt is slightly reduced."
                  : severity === "Pes Cavus" || severity === "High Arch"
                  ? "The medial arch is elevated higher than normal, characteristic of Pes Cavus (high arch)."
                  : "The medial longitudinal arch has collapsed downwards, causing significant biomechanical misalignment between the talus and forefoot."
                }
              </p>
            </div>

            {/* Arch Severity Scale Meter */}
            <div className="arch-meter-card">
              <div className="meter-header">
                <span className="meter-label">Arch Severity Level:</span>
                <strong className="meter-val">{severity}</strong>
              </div>
              <div className="meter-bar">
                <div className={`meter-seg normal ${severity === 'Normal' ? 'active' : ''}`}>Normal</div>
                <div className={`meter-seg mild ${severity === 'Mild' ? 'active' : ''}`}>Mild</div>
                <div className={`meter-seg moderate ${severity === 'Moderate' ? 'active' : ''}`}>Moderate</div>
                <div className={`meter-seg severe ${severity === 'Severe' ? 'active' : ''}`}>Severe</div>
              </div>
            </div>

            {/* Angle Cards Grid */}
            <div className="angle-cards-grid">
              
              {/* Meary's Angle Card */}
              <div className="angle-card">
                <div className="angle-card-top">
                  <span className="angle-title">Meary's Angle</span>
                  <span className={`angle-pill ${Math.abs(diag.mearys_angle?.value_deg || 0) <= 4 ? 'green' : 'red'}`}>
                    {diag.mearys_angle ? `${diag.mearys_angle.value_deg > 0 ? '+' : ''}${diag.mearys_angle.value_deg}°` : 'N/A'}
                  </span>
                </div>
                <div className="angle-big-num">
                  {diag.mearys_angle ? `${diag.mearys_angle.value_deg > 0 ? '+' : ''}${diag.mearys_angle.value_deg}°` : '—'}
                </div>
                <p className="angle-desc">
                  {diag.mearys_angle?.value_deg > 4 
                    ? "Talus dips downward below the forefoot axis, representing medial arch collapse."
                    : diag.mearys_angle?.value_deg < -4
                    ? "Talus is dorsally inclined, typical of a high-arch foot (Pes Cavus)."
                    : "Talus and 1st Metatarsal form a straight continuous line (Normal alignment)."
                  }
                </p>
                <div className="angle-target">Target: <strong>0° ± 4° (Straight line)</strong></div>
              </div>

              {/* Calcaneal Pitch Card */}
              <div className="angle-card">
                <div className="angle-card-top">
                  <span className="angle-title">Calcaneal Pitch</span>
                  <span className={`angle-pill ${diag.calcaneal_pitch?.value_deg >= 18 && diag.calcaneal_pitch?.value_deg <= 30 ? 'green' : 'orange'}`}>
                    {diag.calcaneal_pitch ? `${diag.calcaneal_pitch.value_deg}°` : 'N/A'}
                  </span>
                </div>
                <div className="angle-big-num">
                  {diag.calcaneal_pitch ? `${diag.calcaneal_pitch.value_deg}°` : '—'}
                </div>
                <p className="angle-desc">
                  {diag.calcaneal_pitch?.value_deg < 18 
                    ? "Heel inclination is flatter than normal, confirming rearfoot arch height loss."
                    : "Heel bone inclination is well within normal physiological range (Elevated)."
                  }
                </p>
                <div className="angle-target">Target: <strong>18.0° to 30.0°</strong></div>
              </div>

            </div>

            {/* Observations List */}
            <div className="findings-card">
              <span className="findings-header">📋 Summary of Key Observations:</span>
              <ul className="findings-ul">
                {diag.findings && diag.findings.length > 0 ? (
                  diag.findings.map((f, i) => <li key={i}>{f}</li>)
                ) : (
                  <li>Analyzing radiograph anatomy...</li>
                )}
              </ul>
            </div>

          </div>

        </div>

        {/* 4. In-Depth Technical Details Accordion */}
        <section className="accordion-section">
          <div className="accordion-wrapper">
            <button 
              className="accordion-header-btn" 
              onClick={() => setShowDetails(!showDetails)}
            >
              <div className="acc-left">
                <FileText size={16} className="icon-blue" />
                <span>In-Depth Technical & Morphometrics Data (For Radiologists)</span>
              </div>
              {showDetails ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
            </button>

            {showDetails && (
              <div className="accordion-content">
                <div className="table-responsive">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Anatomical Bone</th>
                        <th>Area (px)</th>
                        <th>% of Radiograph</th>
                        <th>Centroid (X, Y)</th>
                        <th>Aspect Ratio</th>
                        <th>Solidity</th>
                        <th>Orientation</th>
                      </tr>
                    </thead>
                    <tbody>
                      {morphometrics.map((m, idx) => (
                        <tr key={idx}>
                          <td><strong>{m.bone_name}</strong></td>
                          <td>{m.area_px} px</td>
                          <td>{m.area_pct}%</td>
                          <td>({m.centroid[0]}, {m.centroid[1]})</td>
                          <td>{m.aspect_ratio}</td>
                          <td>{m.solidity}</td>
                          <td>{m.orientation_deg}°</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        </section>

      </main>

      {/* Footer */}
      <footer className="footer">
        <div className="footer-content">
          <span>OrthoVision CAD 2026 · Weight-Bearing Lateral Radiographic AI Engine</span>
          <span>YOLO11 Instance Segmentation · Calibrated Orthopedic Geometry</span>
        </div>
      </footer>
    </div>
  );
}
