"""Streamlit interface for Florence-2."""

from __future__ import annotations

import streamlit as st
from PIL import Image, ImageOps

import florence

st.set_page_config(page_title="Florence-2 Studio", page_icon="🖼️", layout="wide")
st.title("Florence-2 Studio")
st.caption("Caption an image, find objects or read text with one small vision model.")


@st.cache_resource(show_spinner="Loading Florence-2. The first run downloads the model…")
def get_model():
    return florence.load()


file = st.file_uploader("Image", type=["png", "jpg", "jpeg", "webp"])
if not file:
    st.info("Upload an image to begin.")
    st.stop()

image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
task = st.selectbox("Task", list(florence.TASKS))
left, right = st.columns(2)
left.image(image, caption="Your image")

if st.button("Run", type="primary"):
    model, processor = get_model()
    with st.spinner("Working…"):
        result = florence.run(model, processor, image, florence.TASKS[task])
    if isinstance(result, str):
        right.markdown(result or "_No text was found._")
    elif found := florence.regions(result):
        right.image(florence.draw(image, result), caption=f"{len(found)} region(s) found")
        right.dataframe({"label": [label for _, label in found]})
    else:
        right.info("Nothing was found.")
