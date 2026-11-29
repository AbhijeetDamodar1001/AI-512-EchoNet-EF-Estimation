## AI-512 | Cardiac EF Estimation Using 3D CNN & Mamba

### Deep Learning-Based Echocardiography Video Analysis

**Team 33 | AI-512 | EchoNet-Dynamic**

A deep learning research project focused on estimating Left Ventricular Ejection Fraction (EF) directly from echocardiography videos using two different video-learning architectures: **3D Convolutional Neural Network (3D CNN)** and **Bidirectional Mamba (BiMamba)**.

---

##  1. About the Project

The heart continuously pumps blood throughout the body. One important measure of cardiac function is Ejection Fraction (EF), which represents the percentage of blood pumped out of the left ventricle during each heartbeat.

Traditionally, EF estimation involves analyzing cardiac images and measuring ventricular volumes.

In this project, we explore a deep learning approach that learns directly from echocardiography video data and predicts EF as a continuous numerical value.

### Our Main Objective

To implement and compare two deep learning architectures for video-based cardiac function estimation:

- **3D CNN:** Learns spatial and temporal features together using 3D convolutions.
- **BiMamba:** Learns temporal relationships using bidirectional sequence processing.

The project evaluates their prediction performance and computational efficiency under a common experimental setup.

---

##  2. Project Objectives

- Develop a video-based cardiac EF prediction pipeline.
- Process echocardiography videos using consistent preprocessing.
- Implement a custom residual 3D CNN architecture.
- Implement a Bidirectional Mamba architecture.
- Compare prediction performance using regression and classification metrics.
- Analyze inference speed and GPU memory consumption.
- Demonstrate video upload and EF prediction through a Streamlit research interface.

---

##  3. Dataset – EchoNet-Dynamic

**Dataset:** EchoNet-Dynamic

EchoNet-Dynamic provides echocardiography videos along with reference cardiac measurements, including Ejection Fraction.

### Dataset Distribution

| Dataset Split | Number of Videos |
|---------------|-----------------:|
| Training      |            7,465 |
| Validation    |            1,288 |
| Testing       |            1,277 |
| **Total**     |       **10,030** |

The predefined dataset splits are used for training, validation and final testing.

---

##  4. Video Preprocessing

Both architectures receive the same prepared video input to maintain a consistent comparison.

| Processing Step | Configuration |
|-----------------|---------------|
| Input Format    |           AVI |
| Number of Frames|            32 |
| Frame Sampling  |       Uniform |
| Image Resolution|     112 × 112 |
| Image Type      |     Grayscale |
| Normalization   |       [-1, 1] |

### Preprocessing Pipeline

Echocardiography Video → Frame Sampling → Resizing → Grayscale Processing → Normalization → Model Input

---

##  5. Deep Learning Architectures

### Model 1: 3D Convolutional Neural Network

The 3D CNN processes multiple video frames as a three-dimensional input.

Unlike a conventional 2D CNN, which processes spatial information within individual frames, 3D convolution operations learn features across:

- Temporal dimension (Time)
- Height
- Width

**Architecture:**

1. 3D Convolutional Stem
2. Residual 3D Blocks
3. Feature Channels: 32 → 64 → 128
4. Global Pooling
5. Fully Connected EF Regression Head

**Trainable Parameters:** 2.07 Million

**Main Idea:** Learn spatial appearance and temporal changes in cardiac motion together.

### Model 2: Bidirectional Mamba (BiMamba)

The BiMamba architecture uses a frame encoder followed by bidirectional sequence processing.

It aims to learn temporal relationships between different frames of the echocardiography video.

**Architecture:**

1. 2D CNN Frame Encoder
2. 256-dimensional feature vector per frame
3. Three Bidirectional Mamba Blocks
4. Attention Pooling
5. Prediction Heads:
   - EF (Main Prediction)
   - EDV (Auxiliary Prediction)
   - ESV (Auxiliary Prediction)

**Trainable Parameters:** 3.48 Million

**Main Idea:** Process the frame sequence in both forward and backward directions to capture temporal context.

---

##  6. Training Methodology

Both models were trained using the same dataset splits and video preprocessing configuration.

| Configuration | Value |
|---------------|-------|
| Maximum Epochs| 30 |
| Early Stopping | Enabled |
| Checkpoint Selection | Validation MAE |
| Best CNN Checkpoint | Epoch 16 |
| Best BiMamba Checkpoint | Epoch 16 |
| Test Videos | 1,277 |

The best model checkpoint was selected using validation Mean Absolute Error (MAE).

The final performance was evaluated separately on the test dataset.

---

##  7. Experimental Results

### Test Set Performance

The following results were obtained on the 1,277-video test split.

| Evaluation Metric | 3D CNN | BiMamba |
|---|---:|---:|
| MAE ↓ | **4.976** | 5.840 |
| RMSE ↓ | **6.710** | 7.871 |
| R² Score ↑ | **0.699** | 0.586 |
| Reduced-EF AUC ↑ | **0.9228** | 0.8955 |
| Sensitivity | **69.1%** | 66.3% |
| Specificity | **94.2%** | 93.0% |

**Key Finding:** The 3D CNN achieved approximately 14.8% lower test MAE compared with BiMamba.

### Understanding the Evaluation Metrics

- **MAE:** Measures the average absolute difference between predicted and actual EF.
- **MSE:** Measures the average squared prediction error.
- **RMSE:** Measures prediction error using the square root of MSE.
- **MAPE:** Measures prediction error as a percentage of actual values.
- **R² Score:** Measures how well the model explains the variation in the target values.
- **AUC:** Evaluates discrimination performance for the reduced-EF classification task.

Note: MAE, RMSE and R² are the regression metrics reported in the main test results. MSE and MAPE are included here as metric concepts, not as reported experimental results.

---

##  8. Computational Performance

Prediction accuracy is important, but computational efficiency also matters when processing medical videos.

### Model Comparison

| Measurement | 3D CNN | BiMamba |
|---|---:|---:|
| Parameters | 2.07 M | 3.48 M |
| Inference / Video | 95.8 ms | 33.5 ms |
| Peak GPU Memory | 183 MB | 220 MB |

### Key Observations

- 3D CNN achieved better prediction accuracy.
- BiMamba achieved faster inference.
- BiMamba was approximately 2.9× faster per video in the measured run.
- 3D CNN used fewer trainable parameters.
- 3D CNN consumed less peak GPU memory in the measured run.

These measurements are specific to the experimental environment and are not universal performance guarantees.

---

##  9. Result Analysis

### Actual vs Predicted EF

The actual-versus-predicted scatter plots compare the reference EF with the model's predicted EF.

A point closer to the diagonal line indicates a prediction closer to the reference value.

### Bland–Altman Analysis

Bland–Altman plots help analyze agreement between predicted and reference EF values.

Reported mean bias:

- 3D CNN: -0.48 EF percentage points
- BiMamba: +0.47 EF percentage points

### Performance Across EF Groups

| EF Group | Videos | 3D CNN MAE | BiMamba MAE |
|---|---:|---:|---:|
| Low EF (<40) | 160 | 8.30 | 10.33 |
| Mid EF (40–<50) | 125 | 6.95 | 8.13 |
| Normal EF (≥50) | 992 | 4.19 | 4.83 |

**Important Observation:** Both models show higher prediction errors in lower-EF cases, indicating an area that requires further improvement.

---

##  10. Overall Project Workflow

Echocardiography AVI Video

        ↓

Video Preprocessing

        ↓

32 Uniformly Sampled Frames

        ↓

Model Selection

        ↓

**3D CNN / Bidirectional Mamba**

        ↓

Spatial and Temporal Feature Learning

        ↓

EF Regression

        ↓

**Predicted Ejection Fraction (%)**

---

##  11. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core Programming |
| PyTorch | Deep Learning Framework |
| OpenCV | Video Processing |
| NumPy | Numerical Computation |
| Pandas | Dataset Handling |
| Scikit-learn | Evaluation and Metrics |
| Mamba / SSM | Temporal Sequence Modelling |
| Streamlit | Research Interface |

---

##  12. Repository Structure

```text
AI-512-EchoNet-EF-Estimation/
│
├── app/
│   └── Application and model-related files
│
├── assets/
│   └── Project assets
│
├── README.md
│
└── Project Jupyter Notebook(s)
```

---

##  13. Application Workflow

A Streamlit-based research interface demonstrates video-based EF prediction.

Application steps:

1. Upload an echocardiography AVI video.
2. Select the available prediction model.
3. Run the video through the selected model.
4. View the estimated EF percentage.

**Runtime Note:** BiMamba requires a compatible environment with the `mamba_ssm` package installed.

---

##  14. Final Conclusion

This project presents a comparative study of two deep learning approaches for cardiac Ejection Fraction estimation using echocardiography videos.

The experimental results demonstrate that:

- The 3D CNN achieved better prediction performance on the test dataset.
- BiMamba provided faster inference in the measured environment.
- Both architectures demonstrated the ability to learn video-based cardiac features.
- Low-EF prediction remains a significant area for further improvement.

The comparison highlights the trade-off between prediction accuracy and computational efficiency in video-based deep learning architectures.

---

##  15. Limitations and Disclaimer

This project is developed for academic and research purposes.

- It is a research prototype, not a certified medical device.
- Predictions must not be used for clinical diagnosis or treatment decisions.
- Generalization to other hospitals, scanners and acquisition protocols has not been established.
- Further research and clinical validation are required.

---

##  Project Information

**Course:** AI-512  
**Team:** Team 33  
**Project:** Cardiac Ejection Fraction Estimation  
**Dataset:** EchoNet-Dynamic  
**Architectures:** 3D CNN and Bidirectional Mamba  
**Task:** Video-Based Cardiac Function Prediction

---

*Exploring Deep Learning for Cardiac Video Analysis.*
