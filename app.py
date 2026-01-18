import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image
import tempfile

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="Tyre Segmentation & Counting",
    page_icon="🛞",
    layout="wide"
)

# ================= CUSTOM CSS =================
st.markdown("""
<style>
.metric-box {
    background-color: #0e1117;
    padding: 22px;
    border-radius: 12px;
    text-align: center;
    color: white;
    font-size: 26px;
    font-weight: bold;
}
.sub-text {
    font-size: 14px;
    color: #b0b0b0;
}
</style>
""", unsafe_allow_html=True)

# ================= TITLE =================
st.title("🛞 Tyre Segmentation & Counting System")
st.write(
    "AI-powered system to **detect, segment, and count tyres** using "
    "**YOLOv8 Instance Segmentation**."
)

# ================= LOAD MODEL =================
@st.cache_resource
def load_model():
    return YOLO("best.pt")  # place best.pt in same folder

model = load_model()

# ================= SIDEBAR =================
st.sidebar.header("⚙️ Inference Settings")

conf_threshold = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.1,
    max_value=1.0,
    value=0.3,
    step=0.05
)

iou_threshold = st.sidebar.slider(
    "IoU Threshold",
    min_value=0.1,
    max_value=1.0,
    value=0.3,
    step=0.05
)

st.sidebar.markdown("---")
st.sidebar.write("**Model:** YOLOv8-Seg")
st.sidebar.write("**Counting Logic:** Mask-based")
st.sidebar.write(
    "Each segmentation mask corresponds to one tyre.\n"
    "This method is robust for overlapping tyres."
)

# ================= FILE UPLOAD =================
uploaded_file = st.file_uploader(
    "📤 Upload a tyre image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Read image
    image = Image.open(uploaded_file).convert("RGB")
    image_np = np.array(image)

    col1, col2 = st.columns(2)

    # ================= ORIGINAL IMAGE =================
    with col1:
        st.subheader("📷 Original Image")
        st.image(image, use_column_width=True)

    # ================= INFERENCE =================
    results = model(
        image_np,
        conf=conf_threshold,
        iou=iou_threshold
    )

    # ================= TYRE COUNT (MASK-BASED) =================
    tyre_count = len(results[0].masks.data)

    # ================= YOLO ANNOTATED IMAGE =================
    annotated_img = results[0].plot()
    annotated_img_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)

    # ================= OUTPUT IMAGE =================
    with col2:
        st.subheader("🧠 Segmentation Output")
        st.image(annotated_img_rgb, use_column_width=True)

    # ================= METRICS =================
    st.markdown("---")
    colA, colB, colC = st.columns(3)

    with colA:
        st.markdown(
            f"""
            <div class="metric-box">
                🛞 {tyre_count}<br>
                <span class="sub-text">Total Tyres Detected</span>
            </div>
            """,
            unsafe_allow_html=True
        )

    with colB:
        st.markdown(
            f"""
            <div class="metric-box">
                🎯 {conf_threshold}<br>
                <span class="sub-text">Confidence Threshold</span>
            </div>
            """,
            unsafe_allow_html=True
        )

    with colC:
        st.markdown(
            f"""
            <div class="metric-box">
                🔁 {iou_threshold}<br>
                <span class="sub-text">IoU Threshold</span>
            </div>
            """,
            unsafe_allow_html=True
        )

    # ================= DOWNLOAD RESULT =================
    st.markdown("---")
    st.subheader("⬇️ Download Result")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        Image.fromarray(annotated_img_rgb).save(tmp.name)
        st.download_button(
            label="Download Annotated Image",
            data=open(tmp.name, "rb"),
            file_name="tyre_segmentation_result.jpg",
            mime="image/jpeg"
        )
