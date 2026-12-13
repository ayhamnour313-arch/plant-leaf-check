import json
from html import escape
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps


APP_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_model():
    from tensorflow import keras

    return keras.models.load_model(APP_DIR / "plant_leaf.keras", compile=False)


def classify(photo, model, labels):
    import tensorflow as tf

    pixels = tf.image.resize(np.asarray(photo), model.input_shape[1:3])
    scores = model(pixels[None, ...], training=False).numpy()[0]
    best = np.argsort(scores)[-3:][::-1]
    return [(labels[i][0], labels[i][1], float(scores[i])) for i in best]


st.set_page_config(page_title="فحص أوراق النباتات", page_icon="🍃", layout="centered")
st.html('''
<style>
    .leaf-intro, .leaf-output { direction: rtl; }
    .leaf-intro {
        background: #17392b; color: #fff; border-radius: 1rem;
        padding: clamp(1.25rem, 5vw, 2rem); margin-bottom: .75rem;
    }
    .leaf-intro h1 { color: #fff; font-size: clamp(1.5rem, 5vw, 2.25rem); margin: 0; }
    .leaf-intro p { color: #dfede0; margin: .5rem 0 0; }
    .leaf-output ol { list-style: none; padding: 0; }
    .leaf-output li {
        display: flex; align-items: center; justify-content: space-between;
        gap: .75rem; padding: .75rem 1rem; margin-bottom: .5rem;
        border: 1px solid #d4e0d4; border-radius: .75rem;
        background: #fff; color: #17392b; overflow-wrap: anywhere;
    }
    .leaf-output li:first-child { background: #e9f4e9; }
    .leaf-output li strong, .leaf-output li bdi { color: #17392b; font-weight: 700; }
    .leaf-output li small { display: block; color: #456053; margin-top: .25rem; }
    .leaf-output bdi { white-space: nowrap; font-variant-numeric: tabular-nums; }
</style>
<header class="leaf-intro" lang="ar">
    <h1>فحص أوراق النباتات</h1>
    <p>صوّر ورقة واحدة بوضوح أو اختَر صورة من المعرض.</p>
</header>
''')

source = st.radio("مصدر الصورة", ("المعرض", "الكاميرا"), horizontal=True)
if source == "الكاميرا":
    upload = st.camera_input("صوّر الورقة")
else:
    upload = st.file_uploader("اختَر صورة الورقة", type=("jpg", "jpeg", "png"), max_upload_size=15)

if upload is None:
    st.stop()

try:
    with Image.open(upload) as original:
        if original.width * original.height > 24_000_000:
            st.error("حجم الصورة كبير. جرّب صورة أصغر.")
            st.stop()
        photo = ImageOps.exif_transpose(original).convert("RGB")
except (OSError, Image.DecompressionBombError):
    st.error("ما قدرنا نقرأ الصورة. جرّب ملف JPG أو PNG.")
    st.stop()

preview = photo.copy()
preview.thumbnail((540, 360))
st.image(preview, caption="صورة الورقة")

if st.button("افحص الصورة", type="primary", width="stretch"):
    with st.spinner("عم نفحص الصورة…"):
        labels = json.loads((APP_DIR / "classes_ar.json").read_text(encoding="utf-8"))
        matches = classify(photo, load_model(), labels)

    cards = []
    for plant, condition, score in matches:
        cards.append(
            f"<li><div><strong>{escape(condition)}</strong>"
            f"<small>{escape(plant)}</small></div><bdi>{score:.1%}</bdi></li>"
        )
    st.html('<section class="leaf-output" lang="ar"><h2>أقرب النتائج</h2><ol>'
            + "".join(cards) + "</ol></section>")
