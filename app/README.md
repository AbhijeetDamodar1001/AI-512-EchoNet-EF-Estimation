# Cardiac EF Predictor UI

A Streamlit research demo that accepts an echocardiography `.avi` video and estimates ejection fraction (EF).

## Recommended model
The UI defaults to the trained 3D-CNN because it performed better than BiMamba on the held-out EchoNet-Dynamic test split:
- 3D-CNN test MAE: 4.976 EF percentage points
- BiMamba test MAE: 5.840 EF percentage points

The UI includes BiMamba as an optional model only if `mamba_ssm` imports successfully.

## Files
- `app.py` — Streamlit user interface
- `models.py` — exact model definitions and training-matched video preprocessing
- `models/3D_CNN_final.pth` — trained 3D-CNN weights
- `models/Mamba_final.pth` — trained BiMamba weights (optional runtime)

## Run on Windows
1. Install Python 3.10 or 3.11 (recommended).
2. Extract this ZIP.
3. Open the extracted folder in VS Code.
4. Open Terminal in VS Code and run:

```bash
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

5. Browser opens at `http://localhost:8501`.
6. Upload an echocardiography `.avi` video and click **Predict Ejection Fraction**.

The 3D-CNN runs on CPU or NVIDIA CUDA. BiMamba requires a compatible Linux/CUDA/PyTorch installation with `mamba-ssm`; it is hidden automatically when that dependency is unavailable.

## Important
This is a research prototype, not a medical device or diagnostic tool. It was trained on EchoNet-Dynamic videos. Performance on videos from other hospitals, scanners, or acquisition protocols has not been established. Do not use its output for clinical decisions.
