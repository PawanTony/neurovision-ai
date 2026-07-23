# NeuroVision AI 🧠 PyTorch & Swin 3D Transformer for Medical Vision

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![MONAI](https://img.shields.io/badge/MONAI-Medical_AI-blue?style=for-the-badge)](https://monai.io)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)

**NeuroVision AI** is an advanced 3D medical image analysis framework engineered for volumetric Brain MRI and CT scan analysis. Utilizing **Swin 3D Vision Transformers** alongside explainable AI (Grad-CAM), NeuroVision AI delivers high-precision diagnostic insights and 3D volumetric visualizations.

---

## 🌟 Key Features

*   🧠 **3D Volumetric Processing**: Native support for NIfTI (`.nii`/`.nii.gz`) and DICOM formats using `NiBabel` and `MONAI`.
*   🚀 **Swin 3D Transformer Backbone**: Deep feature extraction across spatial slices via Vision Transformer architectures (`swin3d_model.pth`).
*   🔍 **Explainable AI (XAI)**: Integrated 3D Grad-CAM heatmaps to visualize specific regions of interest influencing diagnostic predictions.
*   📊 **Interactive 3D Visualizations**: Mesh rendering and surface mapping using `PyVista` and `OpenCV`.
*   ⚡ **Full-Stack Deployment**: High-performance asynchronous API powered by **FastAPI** coupled with an intuitive **Streamlit** dashboard.

---

## 🏗️ Repository Architecture

```
neurovision-ai/
├── 📁 models/          # Swin3D Vision Transformer architectures & model definitions
├── 📁 preprocessing/   # NIfTI volumetric data pipelines, scaling & normalization
├── 📁 training/        # Model training loops, loss functions & checkpoint callbacks
├── 📁 inference/       # Automated inference engine & batch processing scripts
├── 📁 explainability/  # Grad-CAM heatmap generation & diagnostic region mapping
├── 📁 visualization/   # PyVista 3D mesh rendering & slicing tools
├── 📁 backend/         # FastAPI REST service & model serving endpoints
├── 📁 frontend/        # Streamlit interactive diagnostic dashboard
├── 📁 analysis/       # Statistical metrics & evaluation benchmarks
├── 📁 data/            # Sample dataset loaders & slice generator utilities
├── 📄 requirements.txt # Python package dependencies
└── 📄 swin3d_model.pth # Pre-trained Swin3D weights
```

---

## 🛠️ Tech Stack

*   **Deep Learning**: PyTorch, MONAI, PyTorch-Grad-CAM
*   **Medical Data Pipelines**: NiBabel, NumPy, OpenCV
*   **3D Rendering**: PyVista
*   **API & Backend**: FastAPI, Uvicorn
*   **UI Dashboard**: Streamlit

---

## 🚀 Quick Start

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/PawanTony/neurovision-ai.git
cd neurovision-ai
pip install -r requirements.txt
```

### 2. Launch FastAPI Backend
```bash
uvicorn backend.main:app --reload --port 8000
```

### 3. Launch Streamlit Diagnostic Dashboard
```bash
streamlit run frontend/app.py
```

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check out the [issues page](https://github.com/PawanTony/neurovision-ai/issues).

---

<p align="center">Made with ❤️ by <a href="https://github.com/PawanTony">Sai Mani Pawan Kumar</a></p>
