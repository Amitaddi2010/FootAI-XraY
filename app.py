import os
import glob
import gradio as gr
import numpy as np
import cv2
import pandas as pd
from PIL import Image
from pathlib import Path

from src.infer_segmentation import PesPlanusRadiographicAnalyzer

DEFAULT_WEIGHTS = r"f:\Amit\Foot-Dectection\runs\segmentation\pesplanus_bones_seg\weights\best.pt"
TEST_IMG_DIR = r"f:\Amit\Foot-Dectection\dataset_yolo_seg\images\test"

analyzer = None


def get_analyzer(conf_threshold: float = 0.25):
    global analyzer
    if analyzer is None:
        if os.path.exists(DEFAULT_WEIGHTS):
            analyzer = PesPlanusRadiographicAnalyzer(DEFAULT_WEIGHTS, conf_threshold=conf_threshold)
        else:
            raise FileNotFoundError(f"Model weights not found at {DEFAULT_WEIGHTS}. Please train the model first.")
    analyzer.conf_threshold = conf_threshold
    return analyzer


def analyze_foot_xray(image, conf_threshold):
    if image is None:
        empty_html = """
        <div style="background: #ffffff; border: 1px solid #e5edf5; border-radius: 4px; padding: 32px; text-align: left;">
            <span style="font-size: 12px; text-transform: uppercase; letter-spacing: 0.5px; color: #839bc8; font-weight: 400;">Awaiting Input</span>
            <h3 style="font-size: 26px; font-weight: 300; color: #061b31; letter-spacing: -0.26px; margin: 8px 0 12px 0;">No radiograph uploaded</h3>
            <p style="font-size: 14px; line-height: 1.4; color: #50617a; margin: 0;">Upload a lateral weight-bearing radiograph or select one of the clinical cases below to trigger real-time multi-bone segmentation and radiographic angle analysis.</p>
        </div>
        """
        return None, None, empty_html, "", "", pd.DataFrame()

    try:
        current_analyzer = get_analyzer(conf_threshold=conf_threshold)
        annotated_img, results, masks, xai_data = current_analyzer.predict(image, conf=conf_threshold)

        # 1. Primary Diagnosis & Stripe Ledger Card
        staging = results.get("staging", "Unknown")
        severity = results.get("severity_level", "N/A")
        orientation = results.get("orientation", "Unknown")
        num_bones = len(results.get("detected_bones", []))

        # Stripe tone mapping
        status_bg_map = {
            "Severe": "#fff1f2",
            "Moderate": "#fff7ed",
            "Mild": "#fefce8",
            "Normal": "#f0fdf4",
            "High Arch": "#f5f3ff"
        }
        status_text_map = {
            "Severe": "#e11d48",
            "Moderate": "#ea580c",
            "Mild": "#ca8a04",
            "Normal": "#16a34a",
            "High Arch": "#533afd"
        }
        status_border_map = {
            "Severe": "#fecdd3",
            "Moderate": "#fed7aa",
            "Mild": "#fef08a",
            "Normal": "#bbf7d0",
            "High Arch": "#b9b9f9"
        }

        tag_bg = status_bg_map.get(severity, "#f8fafd")
        tag_color = status_text_map.get(severity, "#061b31")
        tag_border = status_border_map.get(severity, "#e5edf5")

        diagnosis_html = f"""
        <div style="background: #ffffff; border: 1px solid #e5edf5; border-radius: 4px; padding: 24px 28px; margin-bottom: 24px;">
            <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 12px;">
                <div>
                    <span style="font-size: 12px; text-transform: uppercase; letter-spacing: 0.5px; color: #839bc8; font-weight: 400;">Diagnostic Staging</span>
                    <h2 style="font-size: 32px; font-weight: 300; color: #061b31; letter-spacing: -0.64px; margin: 4px 0 0 0; line-height: 1.1;">{staging}</h2>
                </div>
                <span style="background: {tag_bg}; color: {tag_color}; border: 1px solid {tag_border}; padding: 4px 12px; border-radius: 9999px; font-weight: 400; font-size: 12px; letter-spacing: -0.12px;">
                    {severity.upper()}
                </span>
            </div>
            <div style="display: flex; gap: 24px; padding-top: 16px; border-top: 1px solid #e5edf5; font-size: 14px; color: #50617a;">
                <div><span style="color: #64748d;">Orientation:</span> <strong style="color: #061b31; font-weight: 400;">{orientation}</strong></div>
                <div><span style="color: #64748d;">Bones Identified:</span> <strong style="color: #533afd; font-weight: 400;">{num_bones} of 11 anatomical classes</strong></div>
            </div>
        </div>
        """

        # 2. Stripe Minimal Stat Blocks (Whisper weight 300, 48px, quiet monument pattern)
        meary = results.get("mearys_angle")
        pitch = results.get("calcaneal_pitch")
        tca = results.get("talocalcaneal_angle")

        meary_val = f"{meary['value_deg']}°" if meary else "—"
        meary_status = meary['status'] if meary else "Not Detected"
        meary_range = meary['normal_range'] if meary else "-4° to +4°"

        pitch_val = f"{pitch['value_deg']}°" if pitch else "—"
        pitch_status = pitch['status'] if pitch else "Not Detected"
        pitch_range = pitch['normal_range'] if pitch else "18° to 30°"

        tca_val = f"{tca['value_deg']}°" if tca else "—"
        tca_status = tca['status'] if tca else "Not Detected"
        tca_range = tca['normal_range'] if tca else "25° to 45°"

        metrics_html = f"""
        <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin-bottom: 24px;">
            <!-- Meary's Angle Stat Block -->
            <div style="background: #ffffff; border: 1px solid #e5edf5; border-radius: 4px; padding: 20px 24px;">
                <div style="font-size: 12px; text-transform: uppercase; letter-spacing: 0.5px; color: #839bc8; font-weight: 400; margin-bottom: 4px;">Meary's Angle</div>
                <div style="font-size: 48px; font-weight: 300; color: #061b31; letter-spacing: -0.96px; line-height: 1.05; font-feature-settings: 'tnum' on;">{meary_val}</div>
                <div style="font-size: 14px; color: #533afd; font-weight: 400; margin-top: 6px;">{meary_status}</div>
                <div style="font-size: 12px; color: #64748d; margin-top: 2px;">Normal: {meary_range}</div>
            </div>

            <!-- Calcaneal Pitch Stat Block -->
            <div style="background: #ffffff; border: 1px solid #e5edf5; border-radius: 4px; padding: 20px 24px;">
                <div style="font-size: 12px; text-transform: uppercase; letter-spacing: 0.5px; color: #839bc8; font-weight: 400; margin-bottom: 4px;">Calcaneal Pitch</div>
                <div style="font-size: 48px; font-weight: 300; color: #061b31; letter-spacing: -0.96px; line-height: 1.05; font-feature-settings: 'tnum' on;">{pitch_val}</div>
                <div style="font-size: 14px; color: #533afd; font-weight: 400; margin-top: 6px;">{pitch_status}</div>
                <div style="font-size: 12px; color: #64748d; margin-top: 2px;">Normal: {pitch_range}</div>
            </div>

            <!-- Talocalcaneal Angle Stat Block -->
            <div style="background: #ffffff; border: 1px solid #e5edf5; border-radius: 4px; padding: 20px 24px;">
                <div style="font-size: 12px; text-transform: uppercase; letter-spacing: 0.5px; color: #839bc8; font-weight: 400; margin-bottom: 4px;">Talocalcaneal</div>
                <div style="font-size: 48px; font-weight: 300; color: #061b31; letter-spacing: -0.96px; line-height: 1.05; font-feature-settings: 'tnum' on;">{tca_val}</div>
                <div style="font-size: 14px; color: #533afd; font-weight: 400; margin-top: 6px;">{tca_status}</div>
                <div style="font-size: 12px; color: #64748d; margin-top: 2px;">Normal: {tca_range}</div>
            </div>
        </div>
        """

        # 3. Stripe Ledger Clinical Decision Trace
        trace = xai_data.get("reasoning_trace", [])
        trace_html = """
        <div style="background: #ffffff; border: 1px solid #e5edf5; border-radius: 4px; padding: 24px 28px;">
            <div style="margin-bottom: 16px;">
                <span style="font-size: 12px; text-transform: uppercase; letter-spacing: 0.5px; color: #839bc8; font-weight: 400;">Decision Audit Trail</span>
                <h4 style="font-size: 20px; font-weight: 300; color: #061b31; letter-spacing: -0.2px; margin: 4px 0 0 0;">Step-by-Step Diagnostic Deduction</h4>
            </div>
        """
        for item in trace:
            is_normal = "NORMAL" in item["status"] or "PASS" in item["status"]
            is_abnormal = "ABNORMAL" in item["status"]
            
            badge_bg = "#f0fdf4" if is_normal else ("#fff1f2" if is_abnormal else "#f8fafd")
            badge_fg = "#16a34a" if is_normal else ("#e11d48" if is_abnormal else "#533afd")
            badge_bd = "#bbf7d0" if is_normal else ("#fecdd3" if is_abnormal else "#e5edf5")

            trace_html += f"""
            <div style="padding: 16px 0; border-top: 1px solid #e5edf5; display: flex; justify-content: space-between; align-items: flex-start; gap: 24px;">
                <div style="flex: 1;">
                    <div style="font-size: 14px; font-weight: 400; color: #061b31; margin-bottom: 4px;">{item['step']}</div>
                    <div style="font-size: 14px; color: #533afd; font-weight: 400; margin-bottom: 2px;">{item['observation']}</div>
                    <div style="font-size: 13px; color: #64748d; line-height: 1.4;">{item['clinical_meaning']}</div>
                </div>
                <span style="background: {badge_bg}; color: {badge_fg}; border: 1px solid {badge_bd}; padding: 3px 10px; border-radius: 9999px; font-size: 11px; font-weight: 400; letter-spacing: 0.2px; white-space: nowrap;">
                    {item['status']}
                </span>
            </div>
            """
        trace_html += "</div>"

        # 4. Bone Morphometry DataFrame
        morphometrics = xai_data.get("morphometrics", [])
        if morphometrics:
            df_morpho = pd.DataFrame([
                {
                    "Anatomical Bone": m["bone_name"],
                    "Area (px)": m["area_px"],
                    "Area (% of X-Ray)": f"{m['area_pct']}%",
                    "Centroid (X, Y)": f"({m['centroid'][0]}, {m['centroid'][1]})",
                    "Aspect Ratio": m["aspect_ratio"],
                    "Solidity": m["solidity"],
                    "Orientation": f"{m['orientation_deg']}°"
                }
                for m in morphometrics
            ])
        else:
            df_morpho = pd.DataFrame()

        # 5. Saliency Heatmap
        saliency_map = xai_data.get("activation_heatmap")

        return annotated_img, saliency_map, diagnosis_html, metrics_html, trace_html, df_morpho

    except Exception as e:
        import traceback
        err_msg = f"Error during analysis: {str(e)}\n{traceback.format_exc()}"
        return None, None, f"<div style='color: #e11d48; padding: 16px; background: #fff1f2; border: 1px solid #fecdd3; border-radius: 4px;'>{err_msg}</div>", "", "", pd.DataFrame()


def build_app():
    sample_images = glob.glob(os.path.join(TEST_IMG_DIR, "*.jpg"))[:8]

    stripe_css = """
    :root {
        --color-indigo-ink: #533afd;
        --color-indigo-hover: #7389ff;
        --color-midnight-ink: #061b31;
        --color-slate: #64748d;
        --color-steel: #50617a;
        --color-smoke: #839bc8;
        --color-pure-white: #ffffff;
        --color-mist: #f8fafd;
        --color-frost: #e5edf5;
        --color-lavender-border: #b9b9f9;
        --color-lilac-border: #d6d9fc;
        --color-periwinkle-wash: #e8e9ff;
        --font-sohne: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }

    body, .gradio-container {
        background-color: #ffffff !important;
        color: #061b31 !important;
        font-family: var(--font-sohne) !important;
        max-width: 1320px !important;
        margin: auto !important;
        font-feature-settings: "ss01" on, "tnum" on !important;
        -webkit-font-smoothing: antialiased;
    }

    /* Remove default shadows */
    *, *:before, *:after {
        box-shadow: none !important;
    }

    /* Stripe 4px border radius everywhere */
    .gr-button, .gr-input, .gr-box, .gr-panel, .gr-tab-item, input, button, select, textarea {
        border-radius: 4px !important;
    }

    /* Stripe Primary Button */
    .primary-btn, button.primary, .gr-button-primary {
        background: #533afd !important;
        color: #ffffff !important;
        border: 1px solid #533afd !important;
        border-radius: 4px !important;
        font-weight: 400 !important;
        font-size: 14px !important;
        padding: 12px 24px !important;
        transition: background 0.15s ease, border-color 0.15s ease !important;
    }
    .primary-btn:hover, button.primary:hover, .gr-button-primary:hover {
        background: #7389ff !important;
        border-color: #7389ff !important;
    }

    /* Secondary / Ghost Buttons */
    .secondary-btn, .gr-button-secondary {
        background: transparent !important;
        color: #533afd !important;
        border: 1px solid #b9b9f9 !important;
        border-radius: 4px !important;
        font-weight: 400 !important;
        font-size: 14px !important;
    }
    .secondary-btn:hover, .gr-button-secondary:hover {
        background: #f8fafd !important;
        border-color: #533afd !important;
    }

    /* Tab navigation - Stripe ledger aesthetic */
    .tab-nav {
        border-bottom: 1px solid #e5edf5 !important;
        margin-bottom: 20px !important;
        gap: 8px !important;
    }
    .tab-nav button {
        border: none !important;
        background: transparent !important;
        color: #64748d !important;
        font-weight: 400 !important;
        font-size: 14px !important;
        letter-spacing: -0.14px !important;
        padding: 10px 16px !important;
        border-bottom: 2px solid transparent !important;
        border-radius: 0px !important;
    }
    .tab-nav button.selected {
        color: #533afd !important;
        border-bottom: 2px solid #533afd !important;
        background: transparent !important;
        font-weight: 400 !important;
    }

    /* Cards, containers & inputs */
    .gr-panel, .gr-box, fieldset {
        background: #ffffff !important;
        border: 1px solid #e5edf5 !important;
    }

    /* Table styling - Clean financial ledger */
    table {
        border-collapse: collapse !important;
        width: 100% !important;
        border: 1px solid #e5edf5 !important;
        border-radius: 4px !important;
        font-size: 13px !important;
    }
    th {
        background: #f8fafd !important;
        color: #061b31 !important;
        font-weight: 400 !important;
        text-transform: uppercase !important;
        font-size: 11px !important;
        letter-spacing: 0.5px !important;
        border-bottom: 1px solid #e5edf5 !important;
        padding: 10px 14px !important;
    }
    td {
        border-bottom: 1px solid #e5edf5 !important;
        padding: 10px 14px !important;
        color: #50617a !important;
        font-feature-settings: 'tnum' on !important;
    }
    """

    with gr.Blocks(title="Stripe Foot AI — Radiographic Flatfoot Diagnostic System") as demo:
        # Header - Stripe Statement Pattern
        gr.HTML(
            """
            <div style="padding: 40px 0 24px 0; border-bottom: 1px solid #e5edf5; margin-bottom: 32px;">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <div>
                        <span style="font-size: 12px; text-transform: uppercase; letter-spacing: 0.5px; color: #839bc8; font-weight: 400;">Radiographic Intelligence</span>
                        <h1 style="font-size: 48px; font-weight: 300; color: #061b31; letter-spacing: -0.96px; margin: 4px 0 8px 0; line-height: 1.05;">Pes Planus Diagnostic Suite</h1>
                        <p style="font-size: 20px; font-weight: 300; color: #64748d; letter-spacing: -0.2px; margin: 0; line-height: 1.4;">Automated multi-bone instance segmentation, calibrated biomechanical angle measurement, and transparent clinical XAI.</p>
                    </div>
                    <div style="text-align: right;">
                        <span style="background: #e8e9ff; color: #533afd; border: 1px solid #b9b9f9; padding: 6px 14px; border-radius: 9999px; font-size: 12px; font-weight: 400; letter-spacing: -0.12px;">
                            YOLO11-seg · 0.995 mAP
                        </span>
                    </div>
                </div>
            </div>
            """
        )

        with gr.Row(equal_height=False):
            with gr.Column(scale=5):
                input_img = gr.Image(label="Weight-Bearing Lateral Foot Radiograph", type="numpy")
                conf_slider = gr.Slider(minimum=0.10, maximum=0.90, value=0.25, step=0.05, label="Detection Confidence Threshold")
                
                with gr.Row():
                    analyze_btn = gr.Button("Analyze Radiograph", variant="primary", elem_classes=["primary-btn"])

                if sample_images:
                    gr.HTML("<div style='margin-top: 24px; font-size: 12px; text-transform: uppercase; letter-spacing: 0.5px; color: #839bc8;'>Clinical Test Repository</div>")
                    gr.Examples(
                        examples=[[img, 0.25] for img in sample_images],
                        inputs=[input_img, conf_slider],
                        label=""
                    )

            with gr.Column(scale=7):
                out_diagnosis = gr.HTML(label="")
                out_metrics = gr.HTML(label="")

                with gr.Tabs():
                    with gr.TabItem("Diagnostic Segmentation & Axes"):
                        out_img = gr.Image(label="Segmented Foot Osseous Contours with Biomechanical Vector Overlays")
                    
                    with gr.TabItem("Cortical Feature Activation"):
                        out_saliency = gr.Image(label="Deep Attention & Articular Saliency Density Map")
                    
                    with gr.TabItem("Clinical Decision Trace"):
                        out_trace = gr.HTML(label="")

                    with gr.TabItem("Bone Morphometrics"):
                        out_table = gr.Dataframe(label="Quantitative Anatomical Measurement Ledger", interactive=False)

        # Trigger on button click
        analyze_btn.click(
            fn=analyze_foot_xray,
            inputs=[input_img, conf_slider],
            outputs=[out_img, out_saliency, out_diagnosis, out_metrics, out_trace, out_table]
        )

        # Auto-trigger on image change
        input_img.change(
            fn=analyze_foot_xray,
            inputs=[input_img, conf_slider],
            outputs=[out_img, out_saliency, out_diagnosis, out_metrics, out_trace, out_table]
        )

        # Methodology section - Stripe 1px hairline divider with 96px vertical rhythm
        gr.HTML(
            """
            <div style="margin-top: 64px; padding-top: 48px; border-top: 1px solid #e5edf5;">
                <span style="font-size: 12px; text-transform: uppercase; letter-spacing: 0.5px; color: #839bc8; font-weight: 400;">Reference Standards</span>
                <h3 style="font-size: 32px; font-weight: 300; color: #061b31; letter-spacing: -0.64px; margin: 4px 0 24px 0;">Orthopedic Diagnostic Criteria</h3>
                
                <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 24px;">
                    <div style="background: #ffffff; border: 1px solid #e5edf5; border-radius: 4px; padding: 24px;">
                        <span style="color: #533afd; font-size: 12px; font-weight: 400; text-transform: uppercase; letter-spacing: 0.5px;">Medial Column</span>
                        <h4 style="font-size: 20px; font-weight: 300; color: #061b31; letter-spacing: -0.2px; margin: 6px 0 10px 0;">Meary's Angle</h4>
                        <p style="font-size: 14px; line-height: 1.4; color: #50617a; margin: 0;">Angle between the longitudinal axis of the talus and the 1st metatarsal shaft. Normal: 0° ± 4°. Values &gt; +4° denote progressive arch sag (flatfoot); negative angles indicate pes cavus.</p>
                    </div>

                    <div style="background: #ffffff; border: 1px solid #e5edf5; border-radius: 4px; padding: 24px;">
                        <span style="color: #533afd; font-size: 12px; font-weight: 400; text-transform: uppercase; letter-spacing: 0.5px;">Rearfoot Stability</span>
                        <h4 style="font-size: 20px; font-weight: 300; color: #061b31; letter-spacing: -0.2px; margin: 6px 0 10px 0;">Calcaneal Pitch</h4>
                        <p style="font-size: 14px; line-height: 1.4; color: #50617a; margin: 0;">Inclination of the inferior calcaneal cortical line relative to the ground baseline. Normal: 18°–30°. Angles &lt; 18° indicate pitch loss; &lt; 10° marks severe collapse.</p>
                    </div>

                    <div style="background: #ffffff; border: 1px solid #e5edf5; border-radius: 4px; padding: 24px;">
                        <span style="color: #533afd; font-size: 12px; font-weight: 400; text-transform: uppercase; letter-spacing: 0.5px;">Subtalar Alignment</span>
                        <h4 style="font-size: 20px; font-weight: 300; color: #061b31; letter-spacing: -0.2px; margin: 6px 0 10px 0;">Talocalcaneal Angle</h4>
                        <p style="font-size: 14px; line-height: 1.4; color: #50617a; margin: 0;">Divergence between the longitudinal talus axis and inferior calcaneus. Normal: 25°–45°. Widening &gt; 45° signals talar plantarflexion into the arch.</p>
                    </div>
                </div>
            </div>
            """
        )

    return demo, stripe_css


if __name__ == "__main__":
    demo, css = build_app()
    demo.launch(server_name="127.0.0.1", server_port=7860, css=css, share=False)
