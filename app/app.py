import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch

from models import CNN3DRegressor, MambaEFRegressor, preprocess_video

APP_DIR = Path(__file__).resolve().parent
CNN_WEIGHTS = APP_DIR / "models" / "3D_CNN_final.pth"
MAMBA_WEIGHTS = APP_DIR / "models" / "Mamba_final.pth"

st.set_page_config(
    page_title="Cardiac EF Predictor",
    page_icon="🫀",
    layout="wide",
)

st.markdown("""
<style>
.main {background: #f7f9fc;}
.block-container {padding-top: 2rem; max-width: 1100px;}
.hero {padding: 1.5rem 1.8rem; border-radius: 18px; background: linear-gradient(120deg,#10243a,#174b68); color: white; margin-bottom: 1.2rem;}
.hero h1 {color: white; margin: 0; font-size: 2.15rem;}
.hero p {color: #dceaf4; margin: .5rem 0 0 0;}
.metric-card {background: white; border: 1px solid #e5eaf0; border-radius: 16px; padding: 1.2rem;}
.small-muted {color: #64748b; font-size: .9rem;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>🫀 Cardiac Function Prediction</h1>
  <p>Video-based Ejection Fraction (EF) estimation from an echocardiography video</p>
</div>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model(model_name, device_name):
    device = torch.device(device_name)
    if model_name == "3D-CNN":
        if not CNN_WEIGHTS.exists():
            raise FileNotFoundError(f"Missing model weights: {CNN_WEIGHTS}")
        model = CNN3DRegressor()
        state = torch.load(CNN_WEIGHTS, map_location=device, weights_only=True)
        model.load_state_dict(state)
    else:
        if not MAMBA_WEIGHTS.exists():
            raise FileNotFoundError(f"Missing model weights: {MAMBA_WEIGHTS}")
        model = MambaEFRegressor(use_aux=True)
        state = torch.load(MAMBA_WEIGHTS, map_location=device, weights_only=True)
        model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model

def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"

col_a, col_b = st.columns([1.15, 0.85], gap="large")
with col_a:
    st.subheader("Upload echocardiography video")
    uploaded = st.file_uploader(
        "Choose an AVI video",
        type=["avi"],
        help="The model was trained on EchoNet-Dynamic grayscale AVI videos."
    )
    st.caption("Expected input: echocardiography video. The app samples 32 frames and resizes them to 112 × 112.")
with col_b:
    st.subheader("Prediction settings")
    model_options = ["3D-CNN"]
    mamba_available = False
    try:
        from mamba_ssm import Mamba  # noqa: F401
        mamba_available = True
    except Exception:
        pass
    if mamba_available:
        model_options.append("BiMamba")
    selected_model = st.selectbox(
        "Choose trained model",
        model_options,
        index=0,
        help="3D-CNN is the recommended model because it achieved better test accuracy in this experiment."
    )
    device = get_device()
    st.info(f"Compute device: **{device.upper()}**")

if not mamba_available:
    st.caption("BiMamba option is hidden because the Mamba runtime is not installed/available. The 3D-CNN model is ready to use.")

if uploaded is not None:
    st.success(f"Video selected: {uploaded.name} ({uploaded.size / (1024*1024):.2f} MB)")
    if st.button("Predict Ejection Fraction", type="primary", use_container_width=True):
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".avi") as tmp:
                tmp.write(uploaded.getbuffer())
                tmp_path = tmp.name

            with st.spinner("Reading video and running the trained model..."):
                video_tensor = preprocess_video(tmp_path)  # [1, 1, 32, 112, 112]
                model = load_model(selected_model, device)
                video_tensor = video_tensor.to(device)

                with torch.inference_mode():
                    output = model(video_tensor)
                    if selected_model == "3D-CNN":
                        prediction = float(output.reshape(-1)[0].cpu())
                    else:
                        prediction = float(output["ef"].reshape(-1)[0].cpu())

            # EF is a percentage; keep the raw model estimate visible.
            category = "Reduced EF (<50%)" if prediction < 50 else "EF ≥50%"
            st.markdown("---")
            st.subheader("Prediction result")
            r1, r2 = st.columns(2)
            with r1:
                st.metric("Predicted Ejection Fraction", f"{prediction:.1f}%")
            with r2:
                st.metric("Model", selected_model)
            st.progress(float(np.clip(prediction / 100.0, 0.0, 1.0)))
            if prediction < 50:
                st.warning(f"Model estimate: {category}")
            else:
                st.success(f"Model estimate: {category}")

            st.caption(
                "This is a research prototype prediction, not a medical diagnosis. "
                "EF thresholds and interpretation must be assessed by a qualified clinician. "
                "The model was trained on EchoNet-Dynamic; performance on videos from other "
                "machines, hospitals, or acquisition protocols is not established."
            )
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            st.info("Check that the uploaded file is a readable AVI echocardiography video and that the model weights are present in the models/ folder.")
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)
else:
    st.markdown("---")
    st.info("Upload an AVI echocardiography video to enable prediction.")

with st.expander("About this research model"):
    st.write(
        "The input video is converted to grayscale, uniformly sampled to 32 frames, "
        "resized to 112×112, scaled to [0,1], then normalized to [-1,1]. "
        "The current recommended model is the trained compact 3D-CNN baseline. "
        "In the held-out EchoNet-Dynamic test split, it achieved MAE 4.976 EF percentage "
        "points; this is an experimental dataset result, not a guarantee for a new video."
    )
