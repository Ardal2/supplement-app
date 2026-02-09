import streamlit as st
import onnxruntime as ort
import numpy as np
import cv2
import json
import os
from PIL import Image

# ==================================================
# Page config
# ==================================================
st.set_page_config(
    page_title="تشخیص داروی تقلبی",
    page_icon="💊",
    layout="centered"
)

# ==================================================
# Custom CSS
# ==================================================
st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}
.block-container {
    padding-top: 2rem;
}
.result-box {
    padding: 1.5rem;
    border-radius: 12px;
    text-align: center;
    font-size: 1.2rem;
    margin-top: 1rem;
}
.fake {
    background-color: #ffe5e5;
    border: 2px solid #ff4b4b;
}
.real {
    background-color: #e8fff3;
    border: 2px solid #00c27a;
}
.footer {
    text-align: center;
    color: #999;
    font-size: 0.85rem;
    margin-top: 3rem;
}
</style>
""", unsafe_allow_html=True)

# ==================================================
# Paths
# ==================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "models_ISI", "counterfeit_detector.onnx")
THRESHOLD_PATH = os.path.join(BASE_DIR, "models_ISI", "threshold.json")

# ==================================================
# Load config & model
# ==================================================
with open(THRESHOLD_PATH, "r", encoding="utf-8") as f:
    cfg = json.load(f)

session = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"]
)

INPUT_NAME = session.get_inputs()[0].name

# ==================================================
# Prediction
# ==================================================
def predict_image(image: Image.Image):
    img = np.array(image.convert("RGB"))
    img = cv2.resize(img, (224, 224))
    img = img.astype(np.float32)
    img = np.expand_dims(img, axis=0)

    probs = session.run(None, {INPUT_NAME: img})[0][0]
    fake_prob = probs[cfg["fake_idx"]]

    return fake_prob

# ==================================================
# UI
# ==================================================
st.markdown("<h1 style='text-align:center'>💊 تشخیص مکمل های ورزشی تقلبی</h1>", unsafe_allow_html=True)
st.markdown(
    "<p style='text-align:center;color:#555'>"
    "تصویر بسته‌بندی مکمل را بارگذاری کنید تا اصالت آن بررسی شود"
    "</p>",
    unsafe_allow_html=True
)

st.markdown("---")

uploaded_file = st.file_uploader(
    "📤 بارگذاری تصویر دارو",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="تصویر بارگذاری‌شده", use_column_width=True)

    with st.spinner("🔍 در حال تحلیل تصویر..."):
        fake_prob = predict_image(image)

    st.markdown("### نتیجه بررسی")

    st.progress(float(fake_prob))

    if fake_prob >= cfg["threshold"]:
        st.markdown(
            f"""
            <div class="result-box fake">
                ❌ <b>داروی تقلبی</b><br>
                احتمال تقلبی بودن: <b>{fake_prob:.2%}</b>
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"""
            <div class="result-box real">
                ✅ <b>داروی اصل</b><br>
                احتمال تقلبی بودن: <b>{fake_prob:.2%}</b>
            </div>
            """,
            unsafe_allow_html=True
        )

else:
    st.info("⬆️ لطفاً یک تصویر بارگذاری کنید")

# ==================================================
# Footer
# ==================================================
st.markdown(
    "<div class='footer'>"
    " ساخته‌شده توسط اردلان وفایی نعمت الهی | پروژه تشخیص مکمل های ورزشی تقلبی"
    "</div>",
    unsafe_allow_html=True
)
