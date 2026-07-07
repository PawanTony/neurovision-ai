import streamlit as st
import torch
import numpy as np
import nibabel as nib
from PIL import Image
from monai.networks.nets import SwinUNETR
import os

# ---------------- UI CONFIG ----------------
st.set_page_config(page_title="NeuroVision-AI", layout="wide")

st.title("🧠 NeuroVision-AI")
st.caption("Transformer-based Brain Tumor Segmentation & Analysis")

device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    model = SwinUNETR(
        spatial_dims=3,
        in_channels=4,
        out_channels=1,
        feature_size=24
    )

    MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "swin3d_model.pth")
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))

    model.to(device)
    model.eval()
    return model

model = load_model()

# ---------------- PREPROCESS ----------------
def normalize(img):
    return (img - np.mean(img)) / (np.std(img) + 1e-8)

def preprocess_nii(file):
    img = nib.load(file).get_fdata()
    img = normalize(img)
    img = np.stack([img]*4, axis=0)

    img = torch.tensor(img, dtype=torch.float32).unsqueeze(0)
    img = torch.nn.functional.interpolate(img, size=(128,128,128), mode='trilinear')

    return img.to(device)

def preprocess_jpg(file):
    img = Image.open(file).convert("L")
    img = np.array(img)

    img = normalize(img)

    # Fake 3D volume
    img = np.stack([img]*128, axis=2)
    img = np.stack([img]*4, axis=0)

    img = torch.tensor(img, dtype=torch.float32).unsqueeze(0)
    img = torch.nn.functional.interpolate(img, size=(128,128,128), mode='trilinear')

    return img.to(device)

# ---------------- FILE UPLOAD ----------------
uploaded_file = st.file_uploader(
    "Upload MRI (.nii.gz or .jpg/.png)",
    type=["nii.gz", "jpg", "png"]
)

if uploaded_file is not None:

    st.image(uploaded_file, caption="Uploaded Input", width=200)

    file_name = uploaded_file.name

    if file_name.endswith(".nii") or file_name.endswith(".nii.gz"):
        with open("temp.nii.gz", "wb") as f:
            f.write(uploaded_file.read())
        img = preprocess_nii("temp.nii.gz")
    else:
        img = preprocess_jpg(uploaded_file)

    if img.std() < 0.01:
        st.warning("⚠️ Image may not be a valid MRI scan")

    # ---------------- PREDICTION ----------------
    with st.spinner("Running AI Model..."):
        with torch.no_grad():
            output = model(img)
            prob = torch.sigmoid(output)
            pred = (prob > 0.5).float()

    pred = pred.cpu().numpy()[0][0]
    prob = prob.cpu().numpy()[0][0]
    img = img.cpu().numpy()[0][0]

    # ---------------- SLICE SELECTOR ----------------
    slice_idx = st.slider(
        "Select MRI Slice",
        0,
        img.shape[2] - 1,
        img.shape[2] // 2
    )

    st.write(f"Slice Index: {slice_idx}")

    # ---------------- DISPLAY ----------------
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Input MRI")
        st.image(img[:, :, slice_idx], clamp=True)

    with col2:
        st.subheader("Predicted Tumor")
        st.image(pred[:, :, slice_idx], clamp=True)

    # ---------------- OVERLAY ----------------
    overlay = img[:, :, slice_idx].copy()
    overlay = np.stack([overlay]*3, axis=-1)

    overlay[:,:,0] += pred[:,:,slice_idx] * 1.0

    st.subheader("Tumor Overlay")
    st.image(overlay, clamp=True)

    # ---------------- HEATMAP ----------------
    heatmap = prob[:, :, slice_idx] * img[:, :, slice_idx]

    st.subheader("Activation Heatmap")
    st.image(heatmap, clamp=True)

    # ---------------- METRICS ----------------
    tumor_pixels = pred.sum()
    total_pixels = pred.size

    tumor_percentage = (tumor_pixels / total_pixels) * 100
    confidence = prob.mean()

    col3, col4, col5 = st.columns(3)

    col3.metric("Tumor Area (%)", f"{tumor_percentage:.2f}%")
    col4.metric("Confidence", f"{confidence:.3f}")
    col5.metric("Tumor Volume (voxels)", int(tumor_pixels))

    # ---------------- DETECTION ----------------
    if tumor_pixels > 50:
        st.error("⚠️ Tumor Detected")
    else:
        st.success("✅ No Tumor Detected")

    # ---------------- BOUNDING BOX ----------------
    coords = np.where(pred[:, :, slice_idx] > 0)

    if len(coords[0]) > 0:
        x_min, x_max = coords[0].min(), coords[0].max()
        y_min, y_max = coords[1].min(), coords[1].max()

        st.write(f"Tumor Region: X[{x_min}-{x_max}], Y[{y_min}-{y_max}]")

    # ---------------- SLICE ANALYSIS ----------------
    slice_tumor = pred[:, :, slice_idx].sum()
    st.write(f"Tumor pixels in this slice: {int(slice_tumor)}")

    # ---------------- AI REPORT ----------------
    st.subheader("📊 AI Analysis Report")

    report = f"""
NeuroVision-AI Tumor Report
--------------------------
Tumor Presence: {"Yes" if tumor_pixels > 50 else "No"}
Tumor Area: {tumor_percentage:.2f}%
Model Confidence: {confidence:.3f}
Total Tumor Volume: {int(tumor_pixels)}
Slice Index: {slice_idx}
"""

    st.text(report)

    st.download_button("Download Report", report, file_name="tumor_report.txt")

    # ---------------- WARNING ----------------
    if tumor_percentage > 5:
        st.error("🚨 High Tumor Volume — Immediate Attention Recommended")

    st.success("✅ Analysis Complete")