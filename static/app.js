/**
 * Foot AI — Intuitive & Understandable Clinical Assistant
 */

document.addEventListener("DOMContentLoaded", () => {
  // State
  let currentCase = null;
  let currentFile = null;
  let currentData = null;
  let currentViewMode = "annotated"; // annotated | saliency | raw | split

  // DOM Elements
  const fileInput = document.getElementById("fileInput");
  const btnTopUpload = document.getElementById("btnTopUpload");
  const btnExportPDF = document.getElementById("btnExportPDF");
  const samplePillsList = document.getElementById("samplePillsList");
  const confSlider = document.getElementById("confSlider");
  const confLabel = document.getElementById("confLabel");

  // Viewer Elements
  const stageSingle = document.getElementById("stageSingle");
  const stageSplit = document.getElementById("stageSplit");
  const mainDisplayImg = document.getElementById("mainDisplayImg");
  const splitRawImg = document.getElementById("splitRawImg");
  const splitAIImg = document.getElementById("splitAIImg");
  const imageWatermark = document.getElementById("imageWatermark");
  const legendChips = document.getElementById("legendChips");

  // Diagnosis Elements
  const verdictBanner = document.getElementById("verdictBanner");
  const verdictTitle = document.getElementById("verdictTitle");
  const verdictBadge = document.getElementById("verdictBadge");
  const verdictDesc = document.getElementById("verdictDesc");
  const scaleCurrentLabel = document.getElementById("scaleCurrentLabel");

  // Angle Elements
  const mearyDegree = document.getElementById("mearyDegree");
  const mearyBadge = document.getElementById("mearyBadge");
  const mearyExplanation = document.getElementById("mearyExplanation");

  const pitchDegree = document.getElementById("pitchDegree");
  const pitchBadge = document.getElementById("pitchBadge");
  const pitchExplanation = document.getElementById("pitchExplanation");

  const findingsList = document.getElementById("findingsList");
  const techTableBody = document.getElementById("techTableBody");

  // Anatomical bone color map (Matches server segmentation palette)
  const BONE_PALETTE = {
    "Calcaneus": { color: "#3250e6", label: "Calcaneus (Heel Bone)" },
    "Talus": { color: "#ffe119", label: "Talus (Ankle Joint)" },
    "Tibia": { color: "#0082c8", label: "Tibia (Shin Bone)" },
    "Fibula": { color: "#f58231", label: "Fibula (Outer Ankle)" },
    "Metatarsal 1": { color: "#f032e6", label: "1st Metatarsal (Big Toe Column)" },
    "Metatarsal 5": { color: "#d2f53c", label: "5th Metatarsal (Outer Edge)" },
    "Navicular": { color: "#fabebe", label: "Navicular (Arch Keystone)" },
    "Cuboid": { color: "#3cb44b", label: "Cuboid (Midfoot Support)" },
    "Medial Cuneiform": { color: "#46f0f0", label: "Medial Cuneiform" },
    "Lateral Cuneiform": { color: "#911eb4", label: "Lateral Cuneiform" },
    "Phalanges": { color: "#008080", label: "Phalanges (Toes)" }
  };

  init();

  function init() {
    setupListeners();
    loadTestCases();
  }

  function setupListeners() {
    // Upload button
    btnTopUpload.addEventListener("click", () => fileInput.click());

    // File Input
    fileInput.addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) {
        currentFile = e.target.files[0];
        currentCase = null;
        
        const reader = new FileReader();
        reader.onload = (re) => {
          mainDisplayImg.src = re.target.result;
          splitRawImg.src = re.target.result;
        };
        reader.readAsDataURL(currentFile);

        document.querySelectorAll(".sample-chip").forEach(c => c.classList.remove("active"));
        analyzeImage();
      }
    });

    // Sensitivity Slider
    confSlider.addEventListener("input", (e) => {
      confLabel.textContent = parseFloat(e.target.value).toFixed(2);
    });
    confSlider.addEventListener("change", () => {
      if (currentCase || currentFile) analyzeImage();
    });

    // View Mode Tabs
    document.querySelectorAll(".vtab[data-vmode]").forEach(tab => {
      tab.addEventListener("click", () => {
        document.querySelectorAll(".vtab[data-vmode]").forEach(t => t.classList.remove("active"));
        tab.classList.add("active");
        setViewMode(tab.dataset.vmode);
      });
    });

    // Print Report
    btnExportPDF.addEventListener("click", () => window.print());
  }

  function setViewMode(mode) {
    currentViewMode = mode;

    if (mode === "split") {
      stageSingle.style.display = "none";
      stageSplit.style.display = "grid";
      if (currentData) {
        splitRawImg.src = currentData.raw_image;
        splitAIImg.src = currentData.annotated_image;
      }
    } else {
      stageSingle.style.display = "flex";
      stageSplit.style.display = "none";

      if (!currentData) return;

      if (mode === "annotated") {
        mainDisplayImg.src = currentData.annotated_image;
        imageWatermark.textContent = "AI Diagnostic Overlay & Angle Vectors";
      } else if (mode === "saliency") {
        mainDisplayImg.src = currentData.saliency_image;
        imageWatermark.textContent = "Deep Attention / Saliency Heatmap";
      } else if (mode === "raw") {
        mainDisplayImg.src = currentData.raw_image;
        imageWatermark.textContent = "Raw Unprocessed Radiograph";
      }
    }
  }

  async function loadTestCases() {
    try {
      const resp = await fetch("/api/test-cases");
      const json = await resp.json();
      renderCasePills(json.cases);

      if (json.cases && json.cases.length > 0) {
        selectCase(json.cases[2] || json.cases[0]);
      }
    } catch (e) {
      console.error("Error loading test cases:", e);
      samplePillsList.innerHTML = `<span style="color:#ea580c;">Failed to load sample cases.</span>`;
    }
  }

  function renderCasePills(cases) {
    samplePillsList.innerHTML = "";
    cases.forEach((c) => {
      const chip = document.createElement("div");
      chip.className = "sample-chip";
      chip.dataset.id = c.id;
      chip.innerHTML = `
        <img src="/api/test-image/${c.filename}" class="chip-img" alt="Case ${c.id}">
        <span class="chip-name">Case #${c.id} (${c.laterality})</span>
      `;
      chip.addEventListener("click", () => selectCase(c));
      samplePillsList.appendChild(chip);
    });
  }

  function selectCase(c) {
    currentCase = c;
    currentFile = null;

    document.querySelectorAll(".sample-chip").forEach(chip => {
      chip.classList.toggle("active", chip.dataset.id == c.id);
    });

    analyzeImage();
  }

  async function analyzeImage() {
    if (!currentCase && !currentFile) return;

    imageWatermark.textContent = "Analyzing foot anatomy & computing angles...";
    const formData = new FormData();
    formData.append("conf_threshold", confSlider.value);

    if (currentFile) {
      formData.append("file", currentFile);
    } else if (currentCase) {
      formData.append("test_filename", currentCase.filename);
    }

    try {
      const resp = await fetch("/api/analyze", {
        method: "POST",
        body: formData
      });
      const data = await resp.json();

      if (data.success) {
        currentData = data;
        updateUI(data);
      } else {
        alert("Analysis error: " + (data.error || "Unknown"));
      }
    } catch (err) {
      console.error("Failed to run analysis:", err);
    }
  }

  function updateUI(data) {
    const diag = data.diagnostics;
    const morpho = data.morphometrics;
    const sev = diag.severity_level || "Normal";

    // 1. Update Display Image
    setViewMode(currentViewMode);

    // 2. Update Verdict Banner
    verdictTitle.textContent = diag.staging || "Normal Foot Alignment";
    verdictBadge.textContent = `${sev.toUpperCase()}`;

    // Verdict styling
    verdictBanner.className = "verdict-banner";
    if (sev === "Normal") {
      verdictBanner.classList.add("normal");
      verdictDesc.textContent = "The foot arch is well-preserved with normal physiological alignment across all medial and rearfoot bone axes.";
    } else if (sev === "Mild") {
      verdictBanner.classList.add("mild");
      verdictDesc.textContent = "Early or mild flattening of the arch is detected. Calcaneal tilt is slightly reduced.";
    } else if (sev === "Pes Cavus" || sev === "High Arch") {
      verdictDesc.textContent = "The arch is elevated higher than normal (Pes Cavus / High Arch pattern).";
    } else {
      verdictDesc.textContent = "The foot arch has collapsed downwards, causing significant biomechanical misalignment between the talus and forefoot.";
    }

    // 3. Update Arch Scale
    scaleCurrentLabel.textContent = sev;
    document.querySelectorAll(".scale-seg").forEach(seg => seg.classList.remove("active"));
    const sevKey = sev.toLowerCase();
    if (sevKey.includes("normal")) {
      document.querySelector(".scale-seg.normal")?.classList.add("active");
    } else if (sevKey.includes("mild")) {
      document.querySelector(".scale-seg.mild")?.classList.add("active");
    } else if (sevKey.includes("moderate")) {
      document.querySelector(".scale-seg.moderate")?.classList.add("active");
    } else {
      document.querySelector(".scale-seg.severe")?.classList.add("active");
    }

    // 4. Update Meary's Angle Card
    if (diag.mearys_angle) {
      const mVal = diag.mearys_angle.value_deg;
      mearyDegree.textContent = `${mVal > 0 ? '+' : ''}${mVal}°`;
      mearyBadge.textContent = diag.mearys_angle.status;

      if (Math.abs(mVal) <= 4.0) {
        mearyBadge.className = "angle-badge normal";
        mearyExplanation.textContent = "Talus and 1st Metatarsal form a straight continuous line, confirming healthy arch support.";
      } else if (mVal > 4.0) {
        mearyBadge.className = "angle-badge";
        mearyExplanation.textContent = `The talus dips downward by ${mVal}° below the forefoot axis, representing medial arch collapse.`;
      } else {
        mearyBadge.className = "angle-badge warn";
        mearyExplanation.textContent = `The talus is angled upwards (${mVal}°), typical of a high-arch foot (Pes Cavus).`;
      }
    }

    // 5. Update Calcaneal Pitch Card
    if (diag.calcaneal_pitch) {
      const pVal = diag.calcaneal_pitch.value_deg;
      pitchDegree.textContent = `${pVal}°`;
      pitchBadge.textContent = diag.calcaneal_pitch.status;

      if (pVal >= 18.0 && pVal <= 30.0) {
        pitchBadge.className = "angle-badge normal";
        pitchExplanation.textContent = "Heel bone inclination is normal, providing standard rearfoot structural height.";
      } else if (pVal < 18.0) {
        pitchBadge.className = "angle-badge warn";
        pitchExplanation.textContent = `Heel inclination is flattened to ${pVal}°, indicating posterior arch height loss.`;
      } else {
        pitchBadge.className = "angle-badge";
        pitchExplanation.textContent = "Heel inclination is steeper than 30°, typical of a high arch.";
      }
    }

    // 6. Update Color Legend Chips
    const detectedBones = new Set(diag.detected_bones || []);
    legendChips.innerHTML = "";
    Object.keys(BONE_PALETTE).forEach(boneName => {
      if (detectedBones.has(boneName)) {
        const item = BONE_PALETTE[boneName];
        const chip = document.createElement("span");
        chip.className = "legend-chip";
        chip.innerHTML = `<span class="legend-color-dot" style="background-color: ${item.color};"></span> ${item.label}`;
        legendChips.appendChild(chip);
      }
    });

    // 7. Update Findings
    findingsList.innerHTML = "";
    (diag.findings || []).forEach(f => {
      const li = document.createElement("li");
      li.textContent = f;
      findingsList.appendChild(li);
    });

    // 8. Update Technical Table
    techTableBody.innerHTML = "";
    (morpho || []).forEach(m => {
      const row = document.createElement("tr");
      row.innerHTML = `
        <td><strong>${m.bone_name}</strong></td>
        <td>${m.area_px} px</td>
        <td>${m.area_pct}%</td>
        <td>(${m.centroid[0]}, ${m.centroid[1]})</td>
        <td>${m.aspect_ratio}</td>
        <td>${m.solidity}</td>
        <td>${m.orientation_deg}°</td>
      `;
      techTableBody.appendChild(row);
    });
  }
});
